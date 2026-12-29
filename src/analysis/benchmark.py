import math
import time
import torch

from src.layers.quant import FakeQuantLinear
from src.layers.transformer import ModelConfig, NanoLLM


def pack_signed_tensor(q: torch.Tensor, bits: int) -> torch.Tensor:
    """ INT4 (2/byte) với INT2 (4/byte) thành uint8."""
    flat = q.reshape(-1).to(torch.int16)
    if bits == 4:
        if flat.numel() % 2 != 0:
            flat = torch.nn.functional.pad(flat, (0, 1))
        u = (flat + 8).clamp(0, 15).to(torch.uint8)
        return (u[0::2] << 4) | (u[1::2] & 0x0F)
    if bits == 2:
        rem = flat.numel() % 4
        if rem != 0:
            flat = torch.nn.functional.pad(flat, (0, 4 - rem))
        u = (flat + 2).clamp(0, 3).to(torch.uint8)
        return (u[0::4] << 6) | (u[1::4] << 4) | (u[2::4] << 2) | u[3::4]
    raise ValueError(f"Unsupported packing bit-width: {bits}")


def measure_packed_weight_mb(model: NanoLLM, w_bits: int) -> dict:
    linear_bytes = 0
    scale_bytes = 0
    other_bytes = 0

    for name, module in model.named_modules():
        if isinstance(module, FakeQuantLinear):
            w = module.weight.detach().float()
            if w_bits >= 16:
                linear_bytes += w.numel() * 2  # FP16
            else:
                q_min, q_max = -(2 ** (w_bits - 1)), (2 ** (w_bits - 1)) - 1
                scale = (w.abs().amax(dim=1, keepdim=True) / max(1, q_max)).clamp(min=1e-6)
                q = torch.round((w / scale).clamp(q_min, q_max))
                packed = pack_signed_tensor(q, w_bits)
                linear_bytes += packed.numel() * packed.element_size()
                scale_bytes += scale.numel() * 2  # FP16 per-channel scale

    # Tied tok_emb / lm_head + RMSNorm parameters stored in FP16
    other_bytes += model.tok_emb.weight.numel() * 2
    for name, p in model.named_parameters():
        if "norm" in name:
            other_bytes += p.numel() * 2

    return {
        "linear_mb": linear_bytes / 1e6,
        "scale_mb": scale_bytes / 1e6,
        "emb_and_norm_mb": other_bytes / 1e6,
        "total_mb": (linear_bytes + scale_bytes + other_bytes) / 1e6,
    }


def estimate_forward_flops(cfg: ModelConfig, seq_len: int) -> dict:
    """Approximate per-sample forward FLOPs for linear ops, attention, and FWHT."""
    linear_params = cfg.n_layers * (4 * cfg.d_model * cfg.d_model + 3 * cfg.d_model * cfg.d_ff)
    matmul_flops = 2 * linear_params * seq_len
    attn_flops = 4 * cfg.n_layers * (seq_len ** 2) * cfg.d_model
    lm_head_flops = 2 * cfg.d_model * cfg.vocab_size * seq_len
    base_flops = matmul_flops + attn_flops + lm_head_flops

    fwht_flops = 0
    if cfg.use_hadamard:
        log_b = math.log2(cfg.hadamard_block)
        # Activation rotation across 7 projections per block (2*D*log2(B) adds/subs + scaling)
        act_dims_per_block = 4 * cfg.d_model + 2 * cfg.d_model + cfg.d_ff
        fwht_flops = int(cfg.n_layers * seq_len * act_dims_per_block * 2 * log_b)

    return {
        "base_gflops": base_flops / 1e9,
        "fwht_gflops": fwht_flops / 1e9,
        "fwht_pct": 100.0 * fwht_flops / max(1, base_flops),
    }


def benchmark_config(
    name: str,
    cfg: ModelConfig,
    batch_size: int = 64,
    seq_len: int = 256,
    warmup: int = 5,
    iters: int = 20,
    device: torch.device = None,
) -> dict:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_amp = device.type == "cuda"
    model = NanoLLM(cfg).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
    y = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)

    for _ in range(warmup):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            _, loss = model(x, y)
        loss.backward()
        optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(iters):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            _, loss = model(x, y)
        loss.backward()
        optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    peak_vram_mb = (torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else 0.0
    tok_sec = (iters * batch_size * seq_len) / max(1e-6, elapsed)
    mem = measure_packed_weight_mb(model, cfg.w_bits if cfg.quant_mode != "none" else 16)
    flops = estimate_forward_flops(cfg, seq_len)

    return {
        "name": name,
        "w_bits": cfg.w_bits if cfg.quant_mode != "none" else 16,
        "a_bits": cfg.a_bits if cfg.quant_mode != "none" else 16,
        "use_hadamard": cfg.use_hadamard,
        "params": model.count_parameters(),
        "packed_linear_mb": mem["linear_mb"],
        "packed_scale_mb": mem["scale_mb"],
        "packed_total_mb": mem["total_mb"],
        "peak_vram_mb": peak_vram_mb,
        "tok_sec": tok_sec,
        "base_gflops": flops["base_gflops"],
        "fwht_overhead_pct": flops["fwht_pct"],
    }


def run_benchmark_suite(batch_size: int = 64, seq_len: int = 256) -> list:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = [
        ("FP16 Baseline", dict(quant_mode="none", w_bits=16, a_bits=16, use_hadamard=False)),
        ("Naive QAT W4A4", dict(quant_mode="qat", w_bits=4, a_bits=4, use_hadamard=False)),
        ("FWHT-QAT W4A4", dict(quant_mode="qat", w_bits=4, a_bits=4, use_hadamard=True, hadamard_block=64)),
        ("FWHT-QAT W2A4", dict(quant_mode="qat", w_bits=2, a_bits=4, use_hadamard=True, hadamard_block=64)),
    ]
    results = []
    for name, overrides in specs:
        cfg = ModelConfig(max_seq_len=seq_len, **overrides)
        res = benchmark_config(name, cfg, batch_size=batch_size, seq_len=seq_len, device=device)
        results.append(res)
        print(
            f"{name:16s} | Linear={res['packed_linear_mb']:5.2f} MB | Total={res['packed_total_mb']:5.2f} MB | "
            f"VRAM={res['peak_vram_mb']:7.1f} MB | {res['tok_sec']:9,.0f} tok/s | FWHT FLOPs +{res['fwht_overhead_pct']:.2f}%"
        )
    return results