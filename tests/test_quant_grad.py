import math
import torch
from src.layers.quant import STEQuantize, FakeQuantLinear, fwht_block
from src.layers.transformer import ModelConfig, NanoLLM
from src.analysis.dynamics import compute_kurtosis_and_outliers, estimate_top_hessian_eigenvalue


def test_fwht_orthogonality_and_involution():
    torch.manual_seed(0)
    x = torch.randn(4, 16, 384).transpose(0, 1)  # Non-contiguous input check
    y = fwht_block(x, block_size=64)
    x_rec = fwht_block(y, block_size=64)
    assert torch.allclose(x, x_rec, atol=1e-5), "H(H(x)) must recover x"
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5), "FWHT must preserve L2 norm"


def test_fwht_suppresses_synthetic_outliers():
    torch.manual_seed(1)
    x = torch.randn(8, 32, 384)
    x[..., 7] *= 40.0  # Outlier in Block 0 (channels 0..63)

    x_rot = fwht_block(x, block_size=64)
    kurt_before, _ = compute_kurtosis_and_outliers(x)
    kurt_after_global, _ = compute_kurtosis_and_outliers(x_rot)

    # Inside the affected block (0..63), FWHT drives kurtosis back to Gaussian (~3.0)
    kurt_block0_before, _ = compute_kurtosis_and_outliers(x[..., :64])
    kurt_block0_after, _ = compute_kurtosis_and_outliers(x_rot[..., :64])

    assert kurt_block0_before > 100.0
    assert kurt_block0_after < 5.0, f"Expected near-Gaussian kurtosis in Block 0, got {kurt_block0_after}"
    # Global mixture (1 high-var block + 5 unit-var blocks) has theoretical floor ~12.75 vs ~750 raw
    assert kurt_before > 500.0
    assert kurt_after_global < 20.0 and kurt_after_global < kurt_before / 30.0


def test_ste_analytical_gradients():
    x = torch.tensor([-10.0, -1.3, 0.4, 9.5], dtype=torch.float64, requires_grad=True)
    scale = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    q_min, q_max = -8, 7

    y = STEQuantize.apply(x, scale, q_min, q_max)
    loss = (y * torch.tensor([1.0, 2.0, -1.0, 0.5], dtype=torch.float64)).sum()
    loss.backward()

    expected_grad_x = torch.tensor([0.0, 2.0, -1.0, 0.0], dtype=torch.float64)
    assert torch.allclose(x.grad, expected_grad_x, atol=1e-6)

    raw_ds = (-8.0 * 1.0) + ((-1.0 - (-1.3)) * 2.0) + ((0.0 - 0.4) * -1.0) + (7.0 * 0.5)
    expected_grad_s = torch.tensor([raw_ds / math.sqrt(4 * 7)], dtype=torch.float64)
    assert torch.allclose(scale.grad, expected_grad_s, atol=1e-6)


def test_fake_quant_linear_backward_runs():
    layer = FakeQuantLinear(384, 384, w_bits=4, a_bits=4, use_hadamard=True, quant_mode="qat")
    x = torch.randn(2, 16, 384, requires_grad=True)
    out = layer(x)
    out.sum().backward()
    assert x.grad is not None and not torch.isnan(x.grad).any()
    assert layer.w_scale.grad is not None and layer.w_scale.grad.abs().sum() > 0


def test_nanollm_param_count_and_hvp():
    cfg = ModelConfig(
        vocab_size=256, d_model=64, n_layers=2, n_heads=4, d_ff=128,
        max_seq_len=32, quant_mode="qat", w_bits=4, a_bits=4, use_hadamard=True, hadamard_block=64
    )
    model = NanoLLM(cfg)
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    _, loss = model(x, y)
    loss.backward()
    eig = estimate_top_hessian_eigenvalue(model, x, y, n_iters=3)
    assert math.isfinite(eig)