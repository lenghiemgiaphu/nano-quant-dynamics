import math
import os
import random
import subprocess
import time
import numpy as np
import torch
import yaml
import argparse
import json

from src.data import MemmapTokenLoader
from src.layers.transformer import ModelConfig, NanoLLM
from src.optim.adamw import CustomAdamW


def set_deterministic(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "?"


def get_lr(step: int, warmup: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate(model, val_loader: MemmapTokenLoader, batch_size: int, device: torch.device, eval_iters: int = 40, use_amp: bool = True):
    model.eval()
    losses = []
    gen = torch.Generator().manual_seed(1337)
    for _ in range(eval_iters):
        x, y = val_loader.sample_batch(batch_size, generator=gen)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(use_amp and device.type == "cuda")):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    mean_loss = float(np.mean(losses))
    return mean_loss, math.exp(min(20.0, mean_loss))


def save_summary(path: str, data: dict):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--data_dir", type=str, default="data/tinystories")
    parser.add_argument("--out_root", type=str, default="outputs")
    parser.add_argument("--init_from", type=str, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--eval_iters", type=int, default=None)
    parser.add_argument("--eval_interval", type=int, default=None)
    parser.add_argument("--allow_scratch", action="store_true")
    parser.add_argument("--resume", action="store_true", help="đang resume (nếu ckpt_last.pt còn)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = args.seed if args.seed is not None else cfg["seed"]
    set_deterministic(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size = args.batch_size if args.batch_size is not None else cfg["train"]["batch_size"]
    max_steps = args.max_steps if args.max_steps is not None else cfg["train"]["max_steps"]
    eval_iters = args.eval_iters if args.eval_iters is not None else cfg["train"].get("eval_iters", 40)
    eval_interval = args.eval_interval if args.eval_interval is not None else cfg["train"]["eval_interval"]
    use_amp = bool(cfg["train"]["use_amp"] and device.type == "cuda")

    out_dir = os.path.join(args.out_root, f"{cfg['experiment_name']}_s{seed}")
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "summary.json")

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
    print(f"[{cfg['experiment_name']}] seed={seed} | device={device} | params={model.count_parameters():,}")

    init_from = args.init_from if args.init_from is not None else cfg["train"].get("init_from")
    if init_from:
        if not os.path.exists(init_from):
            if args.allow_scratch:
                print(f"[Warn] init_from '{init_from}' not found; continuing from scratch (--allow_scratch).")
            else:
                raise FileNotFoundError(
                    f"không thấy: {init_from}. Train baseline first or pass --init_from / --allow_scratch."
                )
        else:
            ckpt = torch.load(init_from, map_location=device, weights_only=False)
            missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
            print(f"Loaded weights from {init_from} (missing={len(missing)}, unexpected={len(unexpected)})")
    elif mcfg.quant_mode in ("ptq", "qat") and not args.allow_scratch:
        raise ValueError(f"Mode '{mcfg.quant_mode}' expects an FP16 checkpoint via init_from or --allow_scratch.")

    train_loader = MemmapTokenLoader(os.path.join(args.data_dir, "train.bin"), mcfg.max_seq_len, device)
    val_loader = MemmapTokenLoader(os.path.join(args.data_dir, "val.bin"), mcfg.max_seq_len, device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # PTQ mode: calibrate on 1 batch and evaluate without gradient updates
    if mcfg.quant_mode == "ptq":
        xb, _ = train_loader.sample_batch(batch_size)
        with torch.no_grad():
            model(xb)
        val_loss, val_ppl = evaluate(model, val_loader, batch_size, device, eval_iters=eval_iters, use_amp=use_amp)
        summary = {
            "experiment": cfg["experiment_name"],
            "seed": seed,
            "git_hash": get_git_hash(),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "params": model.count_parameters(),
            "peak_vram_mb": torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0,
            "best_val_loss": val_loss,
            "best_val_ppl": val_ppl,
            "history": [{"step": 0, "train_loss": val_loss, "val_loss": val_loss, "val_ppl": val_ppl, "grad_norm": 0.0, "tok_sec": 0.0}],
        }
        save_summary(summary_path, summary)
        torch.save({"model": model.state_dict(), "config": cfg, "val_ppl": val_ppl}, os.path.join(out_dir, "ckpt_best.pt"))
        print(f"[PTQ] val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f}")
        return

    # Decoupled weight decay (exclude 1D norms & LSQ scales)
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2 and "scale" not in n]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and (p.ndim < 2 or "scale" in n)]
    optimizer = CustomAdamW(
        [
            {"params": decay_params, "weight_decay": cfg["train"]["weight_decay"]},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg["train"]["lr"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_step = 1
    history, best_val = [], float("inf")
    last_ckpt_path = os.path.join(out_dir, "ckpt_last.pt")
    if args.resume and os.path.exists(last_ckpt_path):
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt.get("step", 0) + 1
        best_val = ckpt.get("best_val", float("inf"))
        history = ckpt.get("history", [])
        print(f"[resume] tiếp tục từ step {start_step}/{max_steps} (best_val={best_val:.4f})")

    t0 = time.time()
    grad_accum = cfg["train"]["grad_accum_steps"]
    tokens_per_step = batch_size * grad_accum * mcfg.max_seq_len

    for step in range(start_step, max_steps + 1):
        lr = get_lr(step, cfg["train"]["warmup_steps"], max_steps, cfg["train"]["lr"], cfg["train"]["min_lr"])
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(grad_accum):
            x, y = train_loader.sample_batch(batch_size)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                _, loss = model(x, y)
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            loss_accum += loss.item()

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"]).item()
        scaler.step(optimizer)
        scaler.update()

        if step % eval_interval == 0 or step == max_steps:
            val_loss, val_ppl = evaluate(model, val_loader, batch_size, device, eval_iters=eval_iters, use_amp=use_amp)
            elapsed = time.time() - t0
            steps_run = step - start_step + 1
            tok_sec = (steps_run * tokens_per_step) / max(1e-6, elapsed)
            rec = {
                "step": step,
                "train_loss": loss_accum,
                "val_loss": val_loss,
                "val_ppl": val_ppl,
                "grad_norm": grad_norm,
                "tok_sec": tok_sec,
            }
            history.append(rec)
            print(f"step {step:4d}/{max_steps} | train {loss_accum:.4f} | val loss {val_loss:.4f} | ppl {val_ppl:.2f} | gnorm {grad_norm:.2f} | {tok_sec:,.0f} tok/s")

            if val_loss < best_val:
                best_val = val_loss
                torch.save({"model": model.state_dict(), "config": cfg, "val_ppl": val_ppl}, os.path.join(out_dir, "ckpt_best.pt"))

            summary = {
                "experiment": cfg["experiment_name"],
                "seed": seed,
                "git_hash": get_git_hash(),
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                "params": model.count_parameters(),
                "peak_vram_mb": torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0,
                "best_val_loss": best_val,
                "best_val_ppl": math.exp(min(20.0, best_val)),
                "history": history,
            }
            save_summary(summary_path, summary)
            tmp_path = last_ckpt_path + ".tmp"
            torch.save({
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "best_val": best_val,
                "history": history,
                "config": cfg,
                "val_ppl": val_ppl,
            }, tmp_path)
            os.replace(tmp_path, last_ckpt_path)

    print(f"Done. Xịn nhất: val_ppl={math.exp(min(20.0, best_val)):.2f} đã lưu vào đây r {out_dir}")


if __name__ == "__main__":
    main()