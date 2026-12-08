import math
from typing import Tuple
import torch


def compute_grid_transpose_indices(
    grid_size: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute row-major <-> column-major permutation indices for a full (grid_size x grid_size) grid.

    Returns:
        row_2_col_idx: (1, L) indices to reorder row-major tokens into column-major order.
        col_2_row_idx: (1, L) inverse indices to restore row-major order.
    """
    rows = torch.arange(grid_size, device=device).unsqueeze(1).expand(grid_size, grid_size)
    cols = torch.arange(grid_size, device=device).unsqueeze(0).expand(grid_size, grid_size)
    col_major_key = (cols * grid_size + rows).reshape(-1)
    row_2_col_idx = torch.argsort(col_major_key).unsqueeze(0)
    col_2_row_idx = torch.argsort(row_2_col_idx, dim=1)
    return row_2_col_idx, col_2_row_idx


def random_masking_spatial(
    x: torch.Tensor, mask_ratio: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Spatial-order-preserving random masking for Vision Mamba MAE (SatMamba-style, arXiv:2502.00435).

    Unlike ViT-MAE, which shuffles visible tokens randomly, sequential SSM encoders rely on
    consistent spatial ordering. Kept visible token indices are sorted ascending so visible
    patches stay in row-major order, and column-major scan permutations are computed for
    4-way cross-scanning.

    Args:
        x: Patch embeddings of shape (B, L, D), where L = H * W.
        mask_ratio: Fraction of patches to mask out in [0, 1).

    Returns:
        x_masked: Visible patch tokens in row-major order, shape (B, L_keep, D).
        mask: Binary mask of shape (B, L), 0 for kept (visible), 1 for masked.
        ids_restore: Indices of shape (B, L) to unshuffle [x_masked, mask_tokens] back to grid order.
        row_2_col_idx: Indices of shape (B, L_keep) permuting visible tokens to column-major order.
        col_2_row_idx: Indices of shape (B, L_keep) permuting column-major visible tokens back to row-major.
    """
    batch_size, num_patches, dim = x.shape
    grid_size = int(math.isqrt(num_patches))
    if grid_size * grid_size != num_patches:
        raise ValueError(f"Expected square patch grid, got L={num_patches}.")

    len_keep = max(1, int(num_patches * (1.0 - mask_ratio)))
    noise = torch.rand(batch_size, num_patches, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)

    # Sort kept indices so visible patches preserve row-major spatial scan order.
    ids_keep_sorted, _ = torch.sort(ids_shuffle[:, :len_keep], dim=1)
    ids_masked = ids_shuffle[:, len_keep:]
    ids_full_shuffle = torch.cat([ids_keep_sorted, ids_masked], dim=1)
    ids_restore = torch.argsort(ids_full_shuffle, dim=1)

    x_masked = torch.gather(
        x, dim=1, index=ids_keep_sorted.unsqueeze(-1).expand(-1, -1, dim)
    )

    mask = torch.ones(batch_size, num_patches, device=x.device)
    mask[:, :len_keep] = 0.0
    mask = torch.gather(mask, dim=1, index=ids_restore)

    # Compute row-major <-> column-major ordering over the visible subset.
    rows = ids_keep_sorted // grid_size
    cols = ids_keep_sorted % grid_size
    col_major_key = cols * grid_size + rows
    row_2_col_idx = torch.argsort(col_major_key, dim=1)
    col_2_row_idx = torch.argsort(row_2_col_idx, dim=1)

    return x_masked, mask, ids_restore, row_2_col_idx, col_2_row_idx
