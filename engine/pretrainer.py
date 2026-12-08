import os
import torch
from tqdm import tqdm

from optim.scheduler import adjust_learning_rate
from utils.checkpoint import save_checkpoint
from utils.dataset import EUROSAT_DEFAULT_MEAN, EUROSAT_DEFAULT_STD
from utils.metrics import AverageMeter
from utils.visualization import plot_training_curves, visualize_reconstruction
from .trainer import BaseTrainer


class Pretrainer(BaseTrainer):
    """Trainer for Vision Mamba Masked Autoencoder pre-training."""

    def __init__(self, model, criterion, config: dict, output_dir: str) -> None:
        super().__init__(model, config, output_dir)
        self.criterion = criterion
        self.patch_size = model.encoder.patch_embed.patch_size
        self.mean = config.get("mean", EUROSAT_DEFAULT_MEAN)
        self.std = config.get("std", EUROSAT_DEFAULT_STD)

    def train_one_epoch(self, train_loader, optimizer, epoch: int) -> dict:
        self.model.train()
        losses = AverageMeter()
        lr = self.config["base_lr"]

        pbar = tqdm(train_loader, desc=f"Pretrain Epoch {epoch + 1}")
        for step, (imgs, _) in enumerate(pbar):
            lr = adjust_learning_rate(
                optimizer, epoch + step / max(1, len(train_loader)), self.config
            )
            imgs = imgs.to(self.device, non_blocking=self.device.type == "cuda")

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                pred, mask = self.model(imgs, mask_ratio=self.config["mask_ratio"])
                loss = self.criterion(imgs, pred, mask, self.patch_size)

            self.scaler.scale(loss).backward()
            if self.config.get("clip_grad"):
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config["clip_grad"]
                )
            self.scaler.step(optimizer)
            self.scaler.update()

            losses.update(loss.item(), imgs.size(0))
            pbar.set_postfix(loss=f"{losses.avg:.4f}", lr=f"{lr:.2e}")
            self.writer.add_scalar(
                "train/loss_step", loss.item(), epoch * len(train_loader) + step
            )

        self.writer.add_scalar("train/loss_epoch", losses.avg, epoch)
        self.writer.add_scalar("train/lr", lr, epoch)
        return {"loss": losses.avg}

    @torch.no_grad()
    def validate(self, val_loader, optimizer, epoch: int) -> dict:
        self.model.eval()
        losses = AverageMeter()

        for step, (imgs, _) in enumerate(val_loader):
            imgs = imgs.to(self.device, non_blocking=self.device.type == "cuda")
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                pred, mask = self.model(imgs, mask_ratio=self.config["mask_ratio"])
                loss = self.criterion(imgs, pred, mask, self.patch_size)

            losses.update(loss.item(), imgs.size(0))

            vis_freq = max(1, self.config.get("vis_freq", 10))
            if step == 0 and epoch % vis_freq == 0:
                vis_path = os.path.join(self.output_dir, f"vis_epoch_{epoch}.png")
                visualize_reconstruction(
                    imgs,
                    pred,
                    mask,
                    self.patch_size,
                    save_path=vis_path,
                    mean=self.mean,
                    std=self.std,
                )

        self.writer.add_scalar("val/loss", losses.avg, epoch)
        self.logger.info(f"Pretrain Val Loss: {losses.avg:.4f}")

        is_best = losses.avg < self.best_metric
        if is_best:
            self.best_metric = losses.avg

        save_checkpoint(
            {
                "epoch": epoch + 1,
                "state_dict": self.model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_loss": self.best_metric,
                "config": self.config,
            },
            is_best,
            self.output_dir,
        )
        return {"loss": losses.avg}

    def on_fit_end(self) -> None:
        if self.train_losses and self.val_losses:
            vis_dir = os.path.join(os.path.dirname(self.output_dir), "visualizations")
            plot_training_curves(
                self.train_losses,
                self.val_losses,
                save_path=os.path.join(vis_dir, "pretrain_loss.png"),
            )
        super().on_fit_end()
