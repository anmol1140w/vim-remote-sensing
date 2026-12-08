import math
from functools import partial
from typing import Optional, Tuple
import torch
import torch.nn as nn

from .patch_embedding import PatchEmbedding
from .pos_embed import get_2d_sincos_pos_embed
from .masking import random_masking_spatial, compute_grid_transpose_indices
from .ssm_block import RMSNorm, VimBlock, CrossScanVimBlock


def _init_vim_weights(module: nn.Module, n_layer: int) -> None:
    if isinstance(module, nn.Linear):
        if module.bias is not None and not getattr(module.bias, "_no_reinit", False):
            nn.init.constant_(module.bias, 0.0)
    elif isinstance(module, (nn.LayerNorm, RMSNorm)):
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias, 0.0)
        nn.init.constant_(module.weight, 1.0)

    for name, param in module.named_parameters(recurse=False):
        if name == "out_proj.weight":
            nn.init.kaiming_uniform_(param, a=math.sqrt(5))
            with torch.no_grad():
                param /= math.sqrt(max(1, n_layer))


class VimEncoder(nn.Module):
    """
    Vision Mamba MAE Encoder (Vim / SatMamba-style).

    Supports:
      - `scan_mode="bidirectional"`: 2-way row-major bidirectional SSM blocks (Vim, arXiv:2401.09417).
      - `scan_mode="cross_scan"`: 4-way row+column bidirectional SSM blocks (SatMamba, arXiv:2502.00435).
    """

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dim: int = 192,
        depth: int = 8,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        scan_mode: str = "cross_scan",
        rms_norm: bool = True,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        if scan_mode not in ("bidirectional", "cross_scan"):
            raise ValueError(
                f"Unsupported scan_mode '{scan_mode}'. Expected 'bidirectional' or 'cross_scan'."
            )

        self.embed_dim = embed_dim
        self.depth = depth
        self.scan_mode = scan_mode

        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches
        grid_size = self.patch_embed.grid_size

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False
        )

        # Precompute full-grid transpose indices for unmasked forward passes (fine-tuning/eval).
        row_2_col, col_2_row = compute_grid_transpose_indices(grid_size, torch.device("cpu"))
        cls_zero = torch.zeros(1, 1, dtype=torch.long)
        self.register_buffer(
            "full_row_2_col_idx", torch.cat([cls_zero, row_2_col + 1], dim=1), persistent=False
        )
        self.register_buffer(
            "full_col_2_row_idx", torch.cat([cls_zero, col_2_row + 1], dim=1), persistent=False
        )

        dpr = [x.item() for x in torch.linspace(0.0, drop_path_rate, depth)]
        block_cls = CrossScanVimBlock if scan_mode == "cross_scan" else VimBlock
        self.blocks = nn.ModuleList(
            [
                block_cls(
                    dim=embed_dim,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    drop_path=dpr[i],
                    rms_norm=rms_norm,
                )
                for i in range(depth)
            ]
        )

        norm_cls = RMSNorm if rms_norm else nn.LayerNorm
        self.norm = norm_cls(embed_dim)

        self.initialize_weights()

    def initialize_weights(self) -> None:
        pos_embed = get_2d_sincos_pos_embed(
            self.embed_dim, self.patch_embed.grid_size, cls_token=True
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        w = self.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.normal_(self.cls_token, std=0.02)

        self.apply(partial(_init_vim_weights, n_layer=self.depth))

    def forward(
        self, x: torch.Tensor, mask_ratio: float = 0.0
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        x = self.patch_embed(x)
        batch_size = x.shape[0]
        x = x + self.pos_embed[:, 1:, :]

        if mask_ratio > 0.0:
            x, mask, ids_restore, row_2_col_p, col_2_row_p = random_masking_spatial(
                x, mask_ratio
            )
            cls_zero = torch.zeros(batch_size, 1, dtype=torch.long, device=x.device)
            row_2_col_idx = torch.cat([cls_zero, row_2_col_p + 1], dim=1)
            col_2_row_idx = torch.cat([cls_zero, col_2_row_p + 1], dim=1)
        else:
            mask, ids_restore = None, None
            row_2_col_idx = self.full_row_2_col_idx.expand(batch_size, -1)
            col_2_row_idx = self.full_col_2_row_idx.expand(batch_size, -1)

        cls_token = (self.cls_token + self.pos_embed[:, :1, :]).expand(batch_size, -1, -1)
        x = torch.cat((cls_token, x), dim=1)

        for block in self.blocks:
            x = block(x, row_2_col_idx=row_2_col_idx, col_2_row_idx=col_2_row_idx)
        x = self.norm(x)
        return x, mask, ids_restore
