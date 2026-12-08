import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """Split 2D satellite images into non-overlapping patch embeddings."""

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dim: int = 192,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(
                f"img_size ({img_size}) must be divisible by patch_size ({patch_size})."
            )
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project (B, C, H, W) image tensor into (B, N, D) patch tokens."""
        _, _, height, width = x.shape
        if height != self.img_size or width != self.img_size:
            raise ValueError(
                f"Input image size ({height}x{width}) does not match expected "
                f"({self.img_size}x{self.img_size})."
            )
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)
