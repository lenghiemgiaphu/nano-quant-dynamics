import argparse
import json
import os
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def plot_convergence(exp_dirs: dict, save_path: str):
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    plotted = 0
    for (label, path), color in zip(exp_dirs.items(), colors):
        summary_file = os.path.join(path, "summary.json")
        if not os.path.exists(summary_file):
            continue
        with open(summary_file) as f:
            hist = json.load(f).get("history", [])
        if not hist:
            continue
        steps = [h["step"] for h in hist]
        ppls = [h["val_ppl"] for h in hist]
        marker = "o" if len(steps) == 1 else None
        ax.plot(steps, ppls, label=label, color=color, linewidth=1.6, marker=marker, markersize=3.5)
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        print("lỗi r, check file plot_paper_figs.py")
        return

    ax.set_xlabel("Optimization Steps")
    ax.set_ylabel("Validation Perplexity ($\\downarrow$)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(save_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")


def plot_layer_dynamics(dynamics_json: str, save_path: str):
    if not os.path.exists(dynamics_json):
        print(f"[Skip] {dynamics_json} not found.")
        return

    with open(dynamics_json) as f:
        data = json.load(f)

    models = data.get("models", {})
    if not models:
        print("lỗi r (check file plot_paper_figs.py)")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.35))

    ref_key = "qat_int4_naive_s42" if "qat_int4_naive_s42" in models else (
        "baseline_fp16_s42" if "baseline_fp16_s42" in models else next(iter(models))
    )
    ref_layers = models[ref_key]["layers"]
    x_idx = [d["layer"] for d in ref_layers]
    kurt_raw = [d["kurtosis_raw"] for d in ref_layers]
    kurt_rot = [d["kurtosis_after_fwht"] for d in ref_layers]

    ax1.plot(x_idx, kurt_raw, "-o", markersize=3.5, color="#d62728", label="Raw Activation")
    ax1.plot(x_idx, kurt_rot, "-s", markersize=3.5, color="#2ca02c", label="Post-FWHT ($B$=64)")
    if "swiglu_kurtosis_raw" in ref_layers[0]:
        sw_raw = [d["swiglu_kurtosis_raw"] for d in ref_layers]
        sw_rot = [d["swiglu_kurtosis_after_fwht"] for d in ref_layers]
        ax1.plot(x_idx, sw_raw, "--^", markersize=3.0, alpha=0.8, color="#8c564b", label="SwiGLU Raw")
        ax1.plot(x_idx, sw_rot, "--v", markersize=3.0, alpha=0.8, color="#17becf", label="SwiGLU Post-FWHT")
    ax1.axhline(3.0, color="gray", linestyle=":", linewidth=1.0, label="Gaussian ($\\kappa$=3)")
    ax1.set_xlabel("Transformer Layer")
    ax1.set_ylabel("Activation Kurtosis")
    ax1.set_yscale("log")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, ncol=1)

    style_map = [
        ("baseline_fp16_s42", "FP16 Baseline", "#1f77b4", "-o"),
        ("ptq_int4_naive_s42", "Naive PTQ W4A4", "#7f7f7f", ":x"),
        ("qat_int4_naive_s42", "Naive QAT W4A4", "#d62728", "--^"),
        ("qat_int4_hadamard_s42", "FWHT-QAT W4A4", "#2ca02c", "-s"),
        ("qat_int2_hadamard_s42", "FWHT-QAT W2A4", "#9467bd", "-d"),
    ]
    for key, label, color, fmt in style_map:
        if key not in models:
            continue
        layers = models[key]["layers"]
        xs = [d["layer"] for d in layers]
        ys = [d["erank_quant"] for d in layers]
        ax2.plot(xs, ys, fmt, markersize=3.5, color=color, linewidth=1.4, label=label)

    ax2.set_xlabel("Transformer Layer")
    ax2.set_ylabel("Effective Rank (eRank)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(save_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_root", type=str, default="outputs")
    parser.add_argument("--fig_dir", type=str, default="report/figs")
    args = parser.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)
    plot_convergence(
        {
            "FP16 Baseline": os.path.join(args.out_root, "baseline_fp16_s42"),
            "Naive QAT (W4A4)": os.path.join(args.out_root, "qat_int4_naive_s42"),
            "FWHT-QAT (W4A4)": os.path.join(args.out_root, "qat_int4_hadamard_s42"),
            "FWHT-QAT (W2A4)": os.path.join(args.out_root, "qat_int2_hadamard_s42"),
        },
        os.path.join(args.fig_dir, "loss_curve.pdf"),
    )
    plot_layer_dynamics(
        os.path.join(args.out_root, "layer_dynamics.json"),
        os.path.join(args.fig_dir, "layer_dynamics.pdf"),
    )


if __name__ == "__main__":
    main()