#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-data/tinystories}"
OUT_ROOT="${OUT_ROOT:-outputs}"
BASE_CKPT="${OUT_ROOT}/baseline_fp16_s42/ckpt_best.pt"

python -m pytest tests/test_quant_grad.py -v

# Hour 1: Baseline FP16
python -m src.engine --config configs/baseline_fp16.yaml --seed 42 --data_dir "$DATA_DIR" --out_root "$OUT_ROOT" --resume

# Hours 2-3: PTQ & QAT Ablations
python -m src.engine --config configs/ptq_int4_naive.yaml --seed 42 --data_dir "$DATA_DIR" --out_root "$OUT_ROOT" --init_from "$BASE_CKPT"
python -m src.engine --config configs/qat_int4_naive.yaml --seed 42 --data_dir "$DATA_DIR" --out_root "$OUT_ROOT" --init_from "$BASE_CKPT" --resume
python -m src.engine --config configs/qat_int4_hadamard.yaml --seed 42 --data_dir "$DATA_DIR" --out_root "$OUT_ROOT" --init_from "$BASE_CKPT" --resume
python -m src.engine --config configs/qat_int2_hadamard.yaml --seed 42 --data_dir "$DATA_DIR" --out_root "$OUT_ROOT" --init_from "$BASE_CKPT" --resume

# Hour 5 (optional multi-seed before final report table): 2 extra seeds for FWHT-QAT W4A4
for s in 101 202; do
  python -m src.engine --config configs/qat_int4_hadamard.yaml --seed "$s" --data_dir "$DATA_DIR" --out_root "$OUT_ROOT" --init_from "$BASE_CKPT" --resume
done

# Hour 4: Quantization dynamics extraction, hardware benchmark & vector PDF figures
python -m src.analysis.benchmark 2>/dev/null || true
python -m scripts.run_analysis --out_root "$OUT_ROOT" --data_dir "$DATA_DIR"
python -m scripts.plot_paper_figs --out_root "$OUT_ROOT" --fig_dir paper/figs