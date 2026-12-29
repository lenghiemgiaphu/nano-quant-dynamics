import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def fwht_block(x: torch.Tensor, block_size: int = 64) -> torch.Tensor:
    """change WALSH HADAMARD to O (D log B)"""
    orig_shape = x.shape
    d = orig_shape[-1]
    if d % block_size != 0:
        raise ValueError(f"Last dim {d} must be divisible by block_size {block_size}")
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size {block_size} must be a positive power of 2")

    n_blocks = d // block_size
    h = x.reshape(-1, n_blocks, block_size)
    step = 1
    while step < block_size:
        h = h.reshape(-1, n_blocks, block_size // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2)
        step *= 2

    return h.reshape(orig_shape) * (block_size ** -0.5)


def _reduce_like(grad: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    """tính tổng các gradient để phù hợp cho target_shape."""
    while grad.ndim > len(target_shape):
        grad = grad.sum(dim=0)
    for dim, size in enumerate(target_shape):
        if size == 1 and grad.shape[dim] != 1:
            grad = grad.sum(dim=dim, keepdim=True)
    return grad


def _functional_lsq(x: torch.Tensor, scale: torch.Tensor, q_min: int, q_max: int) -> torch.Tensor:
    """dùng hàm STE cho hessian hvp."""
    s = scale.clamp(min=1e-6)
    x_clipped = (x / s).clamp(q_min, q_max)
    x_ste = (torch.round(x_clipped) - x_clipped).detach() + x_clipped
    return x_ste * s


class STEQuantize(torch.autograd.Function):
    """lượng tử hóa LSQ đối xứng với STE."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor, q_min: int, q_max: int):
        s = scale.clamp(min=1e-6)
        x_scaled = x / s
        x_clipped = x_scaled.clamp(q_min, q_max)
        x_round = torch.round(x_clipped)

        ctx.save_for_backward(x_scaled, x_round, s)
        ctx.q_min = q_min
        ctx.q_max = q_max
        ctx.scale_shape = scale.shape
        return x_round * s

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_scaled, x_round, s = ctx.saved_tensors
        q_min, q_max = ctx.q_min, ctx.q_max

        lower_mask = x_scaled < q_min
        upper_mask = x_scaled > q_max
        in_bounds = ~(lower_mask | upper_mask)

        grad_x = grad_output * in_bounds.to(grad_output.dtype)

        ds = torch.where(
            lower_mask,
            torch.full_like(x_scaled, float(q_min)),
            torch.where(
                upper_mask,
                torch.full_like(x_scaled, float(q_max)),
                x_round - x_scaled,
            ),
        )

        n_per_scale = max(1, x_scaled.numel() // max(1, s.numel()))
        g_scale = 1.0 / math.sqrt(n_per_scale * max(1, q_max))
        grad_s_full = grad_output * ds * g_scale
        grad_s = _reduce_like(grad_s_full, ctx.scale_shape)

        return grad_x, grad_s, None, None


class FakeQuantLinear(nn.Module):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        w_bits: int = 16,
        a_bits: int = 16,
        use_hadamard: bool = False,
        hadamard_block: int = 64,
        per_channel_weight: bool = True,
        per_token_act: bool = True,
        quant_mode: str = "none",
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.w_bits = w_bits
        self.a_bits = a_bits
        self.use_hadamard = use_hadamard
        self.hadamard_block = hadamard_block
        self.per_channel_weight = per_channel_weight
        self.per_token_act = per_token_act
        self.quant_mode = quant_mode
        self.functional_ste = False  # Toggled during Hessian-Vector Product analysis

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        self.w_qmin, self.w_qmax = self._q_bounds(w_bits)
        self.a_qmin, self.a_qmax = self._q_bounds(a_bits)

        w_scale_shape = (out_features, 1) if per_channel_weight else (1,)
        self.w_scale = nn.Parameter(torch.ones(w_scale_shape), requires_grad=(quant_mode == "qat"))
        self.a_scale = nn.Parameter(
            torch.ones(1),
            requires_grad=(quant_mode == "qat" and not per_token_act),
        )
        self.register_buffer("scales_initialized", torch.tensor(False))

    @staticmethod
    def _q_bounds(bits: int):
        if bits >= 16:
            return 0, 0
        return -(2 ** (bits - 1)), (2 ** (bits - 1)) - 1

    @torch.no_grad()
    def calibrate_scales(self, x_sample: torch.Tensor):
        """Warm-start LSQ / PTQ step sizes from weight and activation statistics."""
        w = fwht_block(self.weight.float(), self.hadamard_block) if self.use_hadamard else self.weight.float()
        if self.w_bits < 16:
            if self.per_channel_weight:
                w_init = 2.0 * w.abs().mean(dim=1, keepdim=True) / math.sqrt(max(1, self.w_qmax))
            else:
                w_init = 2.0 * w.abs().mean().view(1) / math.sqrt(max(1, self.w_qmax))
            self.w_scale.copy_(w_init.clamp(min=1e-5))

        if self.a_bits < 16 and not self.per_token_act:
            x = fwht_block(x_sample.float(), self.hadamard_block) if self.use_hadamard else x_sample.float()
            a_init = 2.0 * x.abs().mean().view(1) / math.sqrt(max(1, self.a_qmax))
            self.a_scale.copy_(a_init.clamp(min=1e-5))

        self.scales_initialized.fill_(True)

    def _apply_quant(self, x: torch.Tensor, scale: torch.Tensor, q_min: int, q_max: int) -> torch.Tensor:
        if self.functional_ste:
            return _functional_lsq(x, scale, q_min, q_max)
        return STEQuantize.apply(x, scale, q_min, q_max)

    def _quant_act(self, x: torch.Tensor) -> torch.Tensor:
        if self.a_bits >= 16:
            return x
        x_fp32 = x.float()
        if self.per_token_act:
            scale = (x_fp32.abs().amax(dim=-1, keepdim=True) / max(1, self.a_qmax)).detach()
            scale = scale.clamp(min=1e-6)
            x_q = self._apply_quant(x_fp32, scale, self.a_qmin, self.a_qmax)
        else:
            x_q = self._apply_quant(x_fp32, self.a_scale.float(), self.a_qmin, self.a_qmax)
        return x_q.to(x.dtype)

    def _quant_weight(self, w: torch.Tensor) -> torch.Tensor:
        if self.w_bits >= 16:
            return w
        w_q = self._apply_quant(w.float(), self.w_scale.float(), self.w_qmin, self.w_qmax)
        return w_q.to(w.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant_mode == "none":
            return F.linear(x, self.weight, self.bias)

        if not self.scales_initialized:
            self.calibrate_scales(x.detach())

        w = self.weight
        if self.use_hadamard:
            x = fwht_block(x, self.hadamard_block)
            w = fwht_block(w, self.hadamard_block)

        x_q = self._quant_act(x)
        w_q = self._quant_weight(w)
        return F.linear(x_q, w_q, self.bias)