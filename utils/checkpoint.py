import os
from typing import Optional
import torch


def save_checkpoint(
    state: dict, is_best: bool, output_dir: str, filename: str = "checkpoint.pth"
) -> None:
    """Save latest checkpoint and optionally overwrite `model_best.pth`."""
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    torch.save(state, filepath)
    if is_best:
        best_filepath = os.path.join(output_dir, "model_best.pth")
        torch.save(state, best_filepath)


def load_checkpoint(
    model,
    optimizer=None,
    scheduler=None,
    filename: str = "checkpoint.pth",
    strict: bool = True,
) -> Optional[dict]:
    """Load checkpoint into model (and optional optimizer/scheduler) and return checkpoint metadata."""
    if not os.path.isfile(filename):
        raise FileNotFoundError(f"No checkpoint found at '{filename}'.")

    checkpoint = torch.load(filename, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=strict)
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    return checkpoint
