from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.layers.quant import FakeQuantLinear


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    d_model: int = 384
    n_layers: int = 10
    n_heads: int = 6
    d_ff: int = 1024
    max_seq_len: int = 256
    dropout: float = 0.0
    quant_mode: str = "none"
    w_bits: int = 16
    a_bits: int = 16
    use_hadamard: bool = False
    hadamard_block: int = 64
    per_channel_weight: bool = True
    per_token_act: bool = True


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        norm = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(x.dtype)


def precompute_rope_cache(seq_len: int, head_dim: int, base: float = 10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    cos = cos[: x.shape[2]].view(1, 1, x.shape[2], d2)
    sin = sin[: x.shape[2]].view(1, 1, x.shape[2], d2)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def _make_linear(in_f: int, out_f: int, cfg: ModelConfig) -> FakeQuantLinear:
    return FakeQuantLinear(
        in_features=in_f,
        out_features=out_f,
        bias=False,
        w_bits=cfg.w_bits,
        a_bits=cfg.a_bits,
        use_hadamard=cfg.use_hadamard,
        hadamard_block=cfg.hadamard_block,
        per_channel_weight=cfg.per_channel_weight,
        per_token_act=cfg.per_token_act,
        quant_mode=cfg.quant_mode,
    )


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = _make_linear(cfg.d_model, cfg.d_model, cfg)
        self.k_proj = _make_linear(cfg.d_model, cfg.d_model, cfg)
        self.v_proj = _make_linear(cfg.d_model, cfg.d_model, cfg)
        self.o_proj = _make_linear(cfg.d_model, cfg.d_model, cfg)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        return self.o_proj(attn_out)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate = _make_linear(cfg.d_model, cfg.d_ff, cfg)
        self.w_up = _make_linear(cfg.d_model, cfg.d_ff, cfg)
        self.w_down = _make_linear(cfg.d_ff, cfg.d_model, cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class NanoLLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Weight tying

        cos, sin = precompute_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Embedding, FakeQuantLinear)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self, exclude_scales: bool = True) -> int:
        if exclude_scales:
            return sum(p.numel() for n, p in self.named_parameters() if "scale" not in n)
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None, return_hidden: bool = False):
        x = self.tok_emb(idx)
        hiddens = []
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
            if return_hidden:
                hiddens.append(x)

        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        if return_hidden:
            return logits, loss, hiddens
        return logits, loss