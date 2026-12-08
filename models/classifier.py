import torch
import torch.nn as nn
from .encoder import VimEncoder


class VimClassifier(nn.Module):
    """
    Vision Mamba Classification Head for EuroSAT fine-tuning or linear probing.
    """

    def __init__(
        self,
        encoder: VimEncoder,
        num_classes: int = 10,
        pool_mode: str = "mean",
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        if pool_mode not in ("mean", "cls"):
            raise ValueError(f"pool_mode must be 'mean' or 'cls', got '{pool_mode}'.")

        self.encoder = encoder
        self.num_classes = num_classes
        self.pool_mode = pool_mode

        embed_dim = encoder.embed_dim
        self.fc_norm = nn.LayerNorm(embed_dim) if pool_mode == "mean" else None
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.xavier_uniform_(self.head.weight)
        nn.init.constant_(self.head.bias, 0.0)

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        latent, _, _ = self.encoder(x, mask_ratio=0.0)
        if self.pool_mode == "mean":
            feats = latent[:, 1:, :].mean(dim=1)
            return self.fc_norm(feats)
        return latent[:, 0, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        return self.head(features)
