from typing import Tuple
import torch
import torch.nn as nn

from .encoder import VimEncoder
from .decoder import VimDecoder


class MaskedAutoencoderVim(nn.Module):
    """
    Masked Autoencoder with Vision Mamba (Vim / SatMamba) backbone for remote sensing.
    """

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dim: int = 192,
        depth: int = 8,
        decoder_embed_dim: int = 96,
        decoder_depth: int = 4,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        scan_mode: str = "cross_scan",
        rms_norm: bool = True,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = VimEncoder(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=depth,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            scan_mode=scan_mode,
            rms_norm=rms_norm,
            drop_path_rate=drop_path_rate,
        )
        self.decoder = VimDecoder(
            num_patches=self.encoder.patch_embed.num_patches,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            decoder_embed_dim=decoder_embed_dim,
            decoder_depth=decoder_depth,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            scan_mode=scan_mode,
            rms_norm=rms_norm,
        )

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """Convert (N, C, H, W) images into (N, L, patch_size**2 * C) patches."""
        p = self.encoder.patch_embed.patch_size
        c = imgs.shape[1]
        h = w = imgs.shape[2] // p
        x = imgs.reshape(imgs.shape[0], c, h, p, w, p)
        x = torch.einsum("nchpwq->nhwpqc", x)
        return x.reshape(imgs.shape[0], h * w, p * p * c)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """Convert (N, L, patch_size**2 * C) patches back into (N, C, H, W) images."""
        p = self.encoder.patch_embed.patch_size
        h = w = int(x.shape[1] ** 0.5)
        c = x.shape[2] // (p * p)
        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], c, h * p, w * p)

    def forward(
        self, imgs: torch.Tensor, mask_ratio: float = 0.75
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        latent, mask, ids_restore = self.encoder(imgs, mask_ratio=mask_ratio)
        pred = self.decoder(latent, ids_restore)
        return pred, mask
