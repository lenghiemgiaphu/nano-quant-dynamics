# nano-quant-dynamics

How does a small Transformer change, layer by layer, when you squeeze it to **4-bit and 2-bit**? This project trains a 19M-parameter language model from scratch and compares several ways of quantizing it. Hadamard rotations (FWHT) are one of them.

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

Results go to `outputs/` (`summary.json` for each run, plus `layer_dynamics.json` and `benchmark.json`). The figures go to `paper/figs/`.

## Results

*To be filled in after the full run. See `paper/main.tex`.*

## Credits

I wrote the model, the quantization code, the training loop and the analysis code. An AI assistant wrote the unit tests (`tests/`), suggested some functions and docstrings, and helped tune memory use for my hardware.
