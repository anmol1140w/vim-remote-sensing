import math
from functools import partial
import torch
import torch.nn as nn

from .pos_embed import get_2d_sincos_pos_embed
from .masking import compute_grid_transpose_indices
from .ssm_block import RMSNorm, VimBlock, CrossScanVimBlock
from .encoder import _init_vim_weights


class VimDecoder(nn.Module):
    """
    Lightweight Vision Mamba MAE Decoder.

    Unshuffles visible tokens and learnable mask tokens back into full 2D spatial order,
    then applies bidirectional or 4-way cross-scan Mamba blocks to reconstruct pixels.
    """

    def __init__(
        self,
        num_patches: int,
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dim: int = 192,
        decoder_embed_dim: int = 96,
        decoder_depth: int = 4,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        scan_mode: str = "cross_scan",
        rms_norm: bool = True,
    ) -> None:
        super().__init__()
        self.num_patches = num_patches
        self.grid_size = int(math.isqrt(num_patches))
        self.decoder_embed_dim = decoder_embed_dim
        self.decoder_depth = decoder_depth

        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False
        )

        row_2_col, col_2_row = compute_grid_transpose_indices(
            self.grid_size, torch.device("cpu")
        )
        cls_zero = torch.zeros(1, 1, dtype=torch.long)
        self.register_buffer(
            "full_row_2_col_idx", torch.cat([cls_zero, row_2_col + 1], dim=1), persistent=False
        )
        self.register_buffer(
            "full_col_2_row_idx", torch.cat([cls_zero, col_2_row + 1], dim=1), persistent=False
        )

        block_cls = CrossScanVimBlock if scan_mode == "cross_scan" else VimBlock
        self.decoder_blocks = nn.ModuleList(
            [
                block_cls(
                    dim=decoder_embed_dim,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    drop_path=0.0,
                    rms_norm=rms_norm,
                )
                for _ in range(decoder_depth)
            ]
        )

        norm_cls = RMSNorm if rms_norm else nn.LayerNorm
        self.decoder_norm = norm_cls(decoder_embed_dim)
        self.decoder_pred = nn.Linear(
            decoder_embed_dim, patch_size * patch_size * in_chans, bias=True
        )

        self.initialize_weights()

    def initialize_weights(self) -> None:
        pos_embed = get_2d_sincos_pos_embed(
            self.decoder_embed_dim, self.grid_size, cls_token=True
        )
        self.decoder_pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        nn.init.normal_(self.mask_token, std=0.02)

        self.apply(partial(_init_vim_weights, n_layer=self.decoder_depth))
        nn.init.xavier_uniform_(self.decoder_embed.weight)
        nn.init.xavier_uniform_(self.decoder_pred.weight)

    def forward(self, x: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        x = self.decoder_embed(x)
        batch_size = x.shape[0]

        num_masked = ids_restore.shape[1] + 1 - x.shape[1]
        mask_tokens = self.mask_token.repeat(batch_size, num_masked, 1)
        x_patches = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_patches = torch.gather(
            x_patches,
            dim=1,
            index=ids_restore.unsqueeze(-1).expand(-1, -1, x.shape[2]),
        )
        x = torch.cat([x[:, :1, :], x_patches], dim=1)
        x = x + self.decoder_pos_embed

        row_2_col_idx = self.full_row_2_col_idx.expand(batch_size, -1)
        col_2_row_idx = self.full_col_2_row_idx.expand(batch_size, -1)

        for block in self.decoder_blocks:
            x = block(x, row_2_col_idx=row_2_col_idx, col_2_row_idx=col_2_row_idx)
        x = self.decoder_norm(x)
        x = self.decoder_pred(x)
        return x[:, 1:, :]
