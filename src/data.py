import os
import numpy as np
import torch


class MemmapTokenLoader:
    """lấy mẫu từ memmap (theo form uint16)."""

    def __init__(self, bin_path: str, seq_len: int, device: torch.device):
        if not os.path.exists(bin_path):
            raise FileNotFoundError(f"Token file not found: {bin_path}. Run scripts/prepare_data.py first.")
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        if len(self.data) <= seq_len + 1:
            raise ValueError(f"Dataset at {bin_path} has {len(self.data)} tokens, needs > {seq_len + 1}.")
        self.seq_len = seq_len
        self.device = device

    def sample_batch(self, batch_size: int, generator: torch.Generator = None):
        max_start = len(self.data) - self.seq_len - 1
        ix = torch.randint(0, max_start, (batch_size,), generator=generator)
        x = torch.stack([torch.from_numpy(self.data[i : i + self.seq_len].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(self.data[i + 1 : i + 1 + self.seq_len].astype(np.int64)) for i in ix])
        if self.device.type == "cuda":
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        else:
            x = x.to(self.device)
            y = y.to(self.device)
        return x, y