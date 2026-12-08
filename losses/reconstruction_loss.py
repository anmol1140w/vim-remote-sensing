import torch
import torch.nn as nn


class MAELoss(nn.Module):
    """MSE reconstruction loss on masked patches with optional per-patch normalization."""

    def __init__(self, norm_pix_loss: bool = True) -> None:
        super().__init__()
        self.norm_pix_loss = norm_pix_loss

    @staticmethod
    def patchify(imgs: torch.Tensor, patch_size: int) -> torch.Tensor:
        c = imgs.shape[1]
        h = w = imgs.shape[2] // patch_size
        x = imgs.reshape(imgs.shape[0], c, h, patch_size, w, patch_size)
        x = torch.einsum("nchpwq->nhwpqc", x)
        return x.reshape(imgs.shape[0], h * w, patch_size * patch_size * c)

    def forward(
        self,
        imgs: torch.Tensor,
        pred: torch.Tensor,
        mask: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        target = self.patchify(imgs, patch_size)

        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True, unbiased=False)
            target = (target - mean) / (var + 1e-6).sqrt()

        loss = ((pred - target) ** 2).mean(dim=-1)
        denom = mask.sum().clamp(min=1.0)
        return (loss * mask).sum() / denom
