import argparse
import gc
import json
import os
import numpy as np
import torch

from src.analysis.benchmark import run_benchmark_suite
from src.analysis.dynamics import analyze_layer_dynamics, estimate_top_hessian_eigenvalue
from src.data import MemmapTokenLoader
from src.engine import evaluate
from src.layers.transformer import ModelConfig, NanoLLM


def load_model_from_ckpt(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    mcfg = ModelConfig(
        **cfg["model"],
        quant_mode=cfg["quant"]["mode"] if cfg["quant"]["enabled"] else "none",
        w_bits=cfg["quant"]["w_bits"],
        a_bits=cfg["quant"]["a_bits"],
        use_hadamard=cfg["quant"]["use_hadamard"],
        hadamard_block=cfg["quant"]["hadamard_block"],
        per_channel_weight=cfg["quant"]["per_channel_weight"],
        per_token_act=cfg["quant"]["per_token_act"],
    )
    model = NanoLLM(mcfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_root", type=str, default="outputs")
    parser.add_argument("--data_dir", type=str, default="data/tinystories")
    parser.add_argument("--eval_iters", type=int, default=40)
    parser.add_argument("--bench_batch_size", type=int, default=64)
    parser.add_argument("--skip_benchmark", action="store_true")
    parser.add_argument("--hessian_iters", type=int, default=15)
    parser.add_argument("--hvp_batch_size", type=int, default=None)
    parser.add_argument("--hvp_seq_len", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    baseline_ckpt = os.path.join(args.out_root, "baseline_fp16_s42", "ckpt_best.pt")
    if not os.path.exists(baseline_ckpt):
        raise FileNotFoundError(f"Baseline checkpoint not found: {baseline_ckpt}")

    model_fp16, base_cfg = load_model_from_ckpt(baseline_ckpt, device)
    seq_len = base_cfg["model"]["max_seq_len"]
    val_loader = MemmapTokenLoader(os.path.join(args.data_dir, "val.bin"), seq_len, device)

    gen = torch.Generator().manual_seed(2026)
    dyn_x, dyn_y = val_loader.sample_batch(16 if device.type == "cpu" else 32, generator=gen)

    # giảm tránh tràn vram (ý tưởng do Gemini)
    hvp_bs = args.hvp_batch_size if args.hvp_batch_size is not None else 4
    hvp_sl = args.hvp_seq_len if args.hvp_seq_len is not None else (64 if device.type == "cpu" else 128)
    hvp_bs = min(hvp_bs, dyn_x.shape[0])
    hvp_sl = min(hvp_sl, seq_len)
    hvp_x, hvp_y = dyn_x[:hvp_bs, :hvp_sl].contiguous(), dyn_y[:hvp_bs, :hvp_sl].contiguous()

    targets = [
        "baseline_fp16_s42",
        "ptq_int4_naive_s42",
        "qat_int4_naive_s42",
        "qat_int4_hadamard_s42",
        "qat_int2_hadamard_s42",
    ]

    analysis = {"baseline_exp": "baseline_fp16_s42", "models": {}, "multiseed": {}}
    print(f"\n=== Quantization Dynamics Analysis (HVP batch={hvp_bs}, seq={hvp_sl}) ===")
    for exp_dir in targets:
        ckpt_path = os.path.join(args.out_root, exp_dir, "ckpt_best.pt")
        if not os.path.exists(ckpt_path):
            print(f"lỗi r, thiếu {ckpt_path}")
            continue

        model_q, q_cfg = load_model_from_ckpt(ckpt_path, device)
        val_loss, val_ppl = evaluate(
            model_q, val_loader, 8 if device.type == "cpu" else 32,
            device, eval_iters=args.eval_iters, use_amp=use_amp
        )
        layer_metrics = analyze_layer_dynamics(
            model_fp16, model_q, dyn_x, hadamard_block=q_cfg["quant"]["hadamard_block"]
        )
        lam_max = estimate_top_hessian_eigenvalue(model_q, hvp_x, hvp_y, n_iters=args.hessian_iters)

        kurt_raw = float(np.mean([m["kurtosis_raw"] for m in layer_metrics]))
        kurt_rot = float(np.mean([m["kurtosis_after_fwht"] for m in layer_metrics]))
        erank = float(np.mean([m["erank_quant"] for m in layer_metrics]))
        cos_sim = float(np.mean([m["cosine_similarity"] for m in layer_metrics]))

        analysis["models"][exp_dir] = {
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "mean_kurtosis_raw": kurt_raw,
            "mean_kurtosis_after_fwht": kurt_rot,
            "mean_erank": erank,
            "mean_cosine_similarity": cos_sim,
            "hessian_lambda_max": lam_max,
            "layers": layer_metrics,
        }
        print(
            f"{exp_dir:24s} | PPL={val_ppl:6.2f} | Kurt(raw)={kurt_raw:6.2f} | "
            f"Kurt(FWHT)={kurt_rot:5.2f} | eRank={erank:6.2f} | Cos={cos_sim:.4f} | lam_max={lam_max:.2f}"
        )

        del model_q
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for prefix in ["baseline_fp16", "qat_int4_hadamard"]:
        ppls = []
        for s in [42, 101, 202]:
            sfile = os.path.join(args.out_root, f"{prefix}_s{s}", "summary.json")
            if os.path.exists(sfile):
                with open(sfile) as f:
                    ppls.append(json.load(f)["best_val_ppl"])
        if ppls:
            std_val = float(np.std(ppls, ddof=1)) if len(ppls) > 1 else 0.0
            analysis["multiseed"][prefix] = {
                "seeds_found": len(ppls),
                "mean_ppl": float(np.mean(ppls)),
                "std_ppl": std_val,
            }
            print(f"[Multi-seed] {prefix}: {np.mean(ppls):.2f} +/- {std_val:.2f} (n={len(ppls)})")

    dyn_path = os.path.join(args.out_root, "layer_dynamics.json")
    with open(dyn_path, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"Saved layer dynamics to {dyn_path}")

    if not args.skip_benchmark:
        print("\n=== Hardware & Packed Memory Benchmark ===")
        bench = run_benchmark_suite(batch_size=args.bench_batch_size, seq_len=seq_len)
        bench_path = os.path.join(args.out_root, "benchmark.json")
        with open(bench_path, "w") as f:
            json.dump(bench, f, indent=2)
        print(f"lưu vô {bench_path} r")


if __name__ == "__main__":
    main()