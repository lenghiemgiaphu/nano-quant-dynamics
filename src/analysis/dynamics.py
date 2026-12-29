import gc
from contextlib import nullcontext
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.layers.quant import FakeQuantLinear, fwht_block


def _math_sdpa_ctx():
    """dùng math backend -> SDPA (CPU và CUDA) tính đạo hàm bậc 2 cho hessian hvp."""
    if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
        return torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH])
    if torch.cuda.is_available():
        return torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True)
    return nullcontext()


def _set_functional_ste(model: nn.Module, enabled: bool):
    for m in model.modules():
        if isinstance(m, FakeQuantLinear):
            m.functional_ste = enabled


@torch.no_grad()
def compute_kurtosis_and_outliers(x: torch.Tensor, sigma_thresh: float = 6.0):
    """Return raw kurtosis (Gaussian=3.0) and fraction of |x - mu| > k*sigma."""
    x_f = x.float().reshape(-1)
    mean = x_f.mean()
    centered = x_f - mean
    var = centered.pow(2).mean().clamp(min=1e-12)
    kurt = (centered.pow(4).mean() / (var.pow(2))).item()
    outlier_ratio = (centered.abs() > sigma_thresh * var.sqrt()).float().mean().item()
    return kurt, outlier_ratio


@torch.no_grad()
def compute_effective_rank(h: torch.Tensor, max_tokens: int = 2048) -> float:
    """định lượng 'representation collapse'."""
    mat = h.float().reshape(-1, h.shape[-1])
    if mat.shape[0] > max_tokens:
        mat = mat[:max_tokens]
    mat = mat - mat.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(mat)
    p = s / s.sum().clamp(min=1e-12)
    p = p[p > 1e-12]
    entropy = -(p * torch.log(p)).sum()
    return torch.exp(entropy).item()


@torch.no_grad()
def analyze_layer_dynamics(
    model_fp16: nn.Module,
    model_quant: nn.Module,
    batch_x: torch.Tensor,
    hadamard_block: int = 64,
):
    """So 2 cái:FP16 baseline vs quantized model layer-by-layer (hidden states + SwiGLU w_down inputs)."""
    model_fp16.eval()
    model_quant.eval()

    swiglu_inputs = []
    hooks = []
    for blk in model_quant.blocks:
        def _hook(_mod, inp, _out):
            swiglu_inputs.append(inp[0].detach())
        hooks.append(blk.ffn.w_down.register_forward_hook(_hook))

    try:
        _, _, h_fp16 = model_fp16(batch_x, return_hidden=True)
        _, _, h_quant = model_quant(batch_x, return_hidden=True)
    finally:
        for h in hooks:
            h.remove()

    metrics = []
    for layer_idx, (hf, hq) in enumerate(zip(h_fp16, h_quant)):
        kurt_raw, out_raw = compute_kurtosis_and_outliers(hq)
        kurt_rot, out_rot = compute_kurtosis_and_outliers(fwht_block(hq, hadamard_block))
        cos_sim = F.cosine_similarity(
            hf.float().reshape(-1, hf.shape[-1]),
            hq.float().reshape(-1, hq.shape[-1]),
            dim=-1,
        ).mean().item()

        entry = {
            "layer": layer_idx,
            "kurtosis_raw": kurt_raw,
            "outlier_ratio_raw": out_raw,
            "kurtosis_after_fwht": kurt_rot,
            "outlier_ratio_after_fwht": out_rot,
            "erank_fp16": compute_effective_rank(hf),
            "erank_quant": compute_effective_rank(hq),
            "cosine_similarity": cos_sim,
        }

        if layer_idx < len(swiglu_inputs):
            sw = swiglu_inputs[layer_idx]
            sk_raw, so_raw = compute_kurtosis_and_outliers(sw)
            sk_rot, so_rot = compute_kurtosis_and_outliers(fwht_block(sw, hadamard_block))
            entry["swiglu_kurtosis_raw"] = sk_raw
            entry["swiglu_outlier_ratio_raw"] = so_raw
            entry["swiglu_kurtosis_after_fwht"] = sk_rot
            entry["swiglu_outlier_ratio_after_fwht"] = so_rot

        metrics.append(entry)
    return metrics


def estimate_top_hessian_eigenvalue(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    n_iters: int = 15,
) -> float:
    """Power iteration using O(P)-memory Hessian-Vector Products in FP32."""
    model.eval()
    params = [p for n, p in model.named_parameters() if p.requires_grad and "scale" not in n]

    torch.manual_seed(0)
    v = [torch.randn_like(p, dtype=torch.float32) for p in params]

    def normalize(vecs):
        norm = torch.sqrt(sum(t.float().pow(2).sum() for t in vecs)).clamp(min=1e-12)
        return [t / norm for t in vecs]

    v = normalize(v)
    eigval = 0.0

    _set_functional_ste(model, True)
    try:
        with _math_sdpa_ctx():
            for _ in range(n_iters):
                model.zero_grad(set_to_none=True)
                _, loss = model(x, y)
                grads = torch.autograd.grad(loss.float(), params, create_graph=True, allow_unused=True)
                gv = sum(
                    (g * vi).sum()
                    for g, vi in zip(grads, v)
                    if g is not None
                )
                hvp = torch.autograd.grad(gv, params, retain_graph=False, allow_unused=True)
                hvp = [
                    h.detach().float() if h is not None else torch.zeros_like(p, dtype=torch.float32)
                    for h, p in zip(hvp, params)
                ]
                eigval = sum((vi * hi).sum() for vi, hi in zip(v, hvp)).item()
                v = normalize(hvp)

                # Free double-backward graph before the next iteration allocates a new one
                del loss, grads, gv, hvp
                model.zero_grad(set_to_none=True)
                gc.collect()
                if x.is_cuda:
                    torch.cuda.empty_cache()
    finally:
        _set_functional_ste(model, False)

    return eigval