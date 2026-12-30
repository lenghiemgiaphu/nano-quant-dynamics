# nano-quant-dynamics

How does a small Transformer change, layer by layer, when you squeeze it to **4-bit and 2-bit**? This project trains a 19M-parameter language model from scratch and compares several ways of quantizing it. Hadamard rotations (FWHT) are one of them.

## Project structure

```text
├── configs/      # YAML configs for FP16, PTQ, and QAT runs
├── notebooks/    # Executed Google Colab training & evaluation notebooks
├── paper/        # LaTeX source for the technical paper
├── results/      # Logged Colab metrics, JSON summaries, and figures
├── scripts/      # CLI scripts for data prep and ablation runs
├── src/          # Core Transformer, quantization, optimizer, and analysis code
└── tests/        # Unit tests for STE gradients, FWHT, and HVP
```

## What's inside

| Component | File |
|---|---|
| Decoder-only LM (RMSNorm, RoPE, SwiGLU, tied embeddings) | `src/layers/transformer.py` |
| Fake-quant linear layer: LSQ step sizes + custom STE backward | `src/layers/quant.py` |
| Block-wise Fast Walsh–Hadamard Transform, O(D log B) | `src/layers/quant.py` |
| AdamW written from scratch (decoupled weight decay) | `src/optim/adamw.py` |
| Training loop (AMP, grad accumulation, cosine LR) | `src/engine.py` |
| Analysis: kurtosis, outliers, effective rank, top Hessian eigenvalue (HVP) | `src/analysis/dynamics.py` |
| Packed INT4/INT2 memory and throughput benchmark | `src/analysis/benchmark.py` |

## Experiments

All runs use TinyStories with a 4096-token BPE tokenizer trained in `scripts/prepare_data.py`.

| Config | Method | W / A bits |
|---|---|---|
| `baseline_fp16` | full-precision training | 16 / 16 |
| `ptq_int4_naive` | post-training quantization | 4 / 4 |
| `qat_int4_naive` | quantization-aware training | 4 / 4 |
| `qat_int4_hadamard` | QAT + FWHT rotation | 4 / 4 |
| `qat_int2_hadamard` | QAT + FWHT rotation | 2 / 4 |

Every quantized run starts from the FP16 checkpoint.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests -v                       # unit tests (CPU, ~15 s)

# smoke test on random tokens
python scripts/prepare_data.py --synthetic --out_dir data/synthetic
python -m src.engine --config configs/baseline_fp16.yaml --data_dir data/synthetic \
       --out_root outputs_smoke --max_steps 4 --eval_interval 2 --eval_iters 2 --batch_size 4

# full pipeline (single GPU, several hours)
python scripts/prepare_data.py --out_dir data/tinystories
bash scripts/run_ablation.sh
```

Local runs write to `outputs/` (`summary.json` per run, plus `layer_dynamics.json` and `benchmark.json`). The Colab artifacts and figures behind the numbers below are saved in [`results/`](results/).

## Results

These results come from one Tesla T4 on free Google Colab (about 5.2 GPU-hours). The baseline trains for 6,000 steps. Each QAT run fine-tunes the baseline for 1,000 steps. FWHT-QAT W4A4 is the mean ± std over seeds 42, 101 and 202; the other rows use seed 42.

| Method | W / A | Val PPL ↓ | Gap to FP16 | Size (MB) | Train tok/s |
|---|---|---|---|---|---|
| FP16 baseline | 16 / 16 | 4.72 | – | 38.55 | 52.2k |
| Naive PTQ | 4 / 4 | 5.79 | +22.8% | 12.09 | – |
| Naive QAT | 4 / 4 | 5.12 | +8.6% | 12.09 | 22.8k |
| **FWHT-QAT** | 4 / 4 | **4.91 ± 0.02** | **+4.1%** | 12.09 | 9.6k |
| FWHT-QAT | 2 / 4 | 5.26 | +11.4% | 7.66 | 9.6k |

Main findings:

- **The Hadamard rotation more than halves the gap that QAT leaves.** At W4A4 the gap to FP16 falls from 8.6% to 4.1%. The improvement (0.21 PPL) is about 11× the seed-to-seed spread. With 2-bit weights the model still beats 4-bit PTQ.
- **The outliers sit in one place.** The residual stream is nearly Gaussian (kurtosis about 3.5). The input to the SwiGLU down-projection is heavy-tailed: its mean kurtosis is 86, and in layer 4 it reaches 272. FWHT brings it down to 4.7. QAT does not remove these outliers; the rotation hides them from the quantizer.
- **The QAT models end up in flatter regions of the loss.** The top Hessian eigenvalue is 59.5 for FP16, 37.1 for naive QAT and 18.9 for FWHT-QAT. Effective rank stays within 1% of FP16, so the representations do not collapse.
- **FLOPs underestimate the real cost.** FWHT adds 0.94% FLOPs, yet training runs 2.4× slower than naive QAT. My FWHT is unfused, and the slowdown comes from memory traffic.

Limitations: the quantization is simulated (fake-quant), only FWHT-QAT W4A4 is repeated over seeds, and there is no naive W2A4 run to compare the 2-bit result against. Details are in [`paper/final_paper.pdf`](paper/final_paper.pdf).

## Credits

I wrote the model, the quantization code, the training loop and the analysis code. An AI assistant wrote the unit tests (`tests/`), suggested some functions and docstrings, and helped tune memory use for my hardware.
