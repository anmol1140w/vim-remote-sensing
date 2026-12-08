import os
from typing import Optional, Sequence
import torch
from tqdm import tqdm

from optim.scheduler import adjust_learning_rate
from utils.checkpoint import save_checkpoint
from utils.metrics import AverageMeter, calculate_metrics
from utils.visualization import plot_training_curves
from .trainer import BaseTrainer


class Finetuner(BaseTrainer):
    """Trainer for Vision Mamba downstream classification fine-tuning."""

    def __init__(
        self,
        model,
        criterion,
        config: dict,
        output_dir: str,
        class_names: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__(model, config, output_dir)
        self.criterion = criterion
        self.best_acc = 0.0
        self.val_accs = []
        self.class_names = list(class_names) if class_names is not None else None

    def train_one_epoch(self, train_loader, optimizer, epoch: int) -> dict:
        self.model.train()
        losses = AverageMeter()
        accs = AverageMeter()
        lr = self.config["base_lr"]

        pbar = tqdm(train_loader, desc=f"Finetune Epoch {epoch + 1}")
        for step, (imgs, targets) in enumerate(pbar):
            lr = adjust_learning_rate(
                optimizer, epoch + step / max(1, len(train_loader)), self.config
            )
            imgs = imgs.to(self.device, non_blocking=self.device.type == "cuda")
            targets = targets.to(self.device, non_blocking=self.device.type == "cuda")

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs = self.model(imgs)
                loss = self.criterion(outputs, targets)

            self.scaler.scale(loss).backward()
            if self.config.get("clip_grad"):
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config["clip_grad"]
                )
            self.scaler.step(optimizer)
            self.scaler.update()

            acc = (outputs.argmax(dim=1) == targets).float().mean()
            losses.update(loss.item(), imgs.size(0))
            accs.update(acc.item(), imgs.size(0))
            pbar.set_postfix(
                loss=f"{losses.avg:.4f}", acc=f"{accs.avg:.4f}", lr=f"{lr:.2e}"
            )

        self.writer.add_scalar("train/loss", losses.avg, epoch)
        self.writer.add_scalar("train/acc", accs.avg, epoch)
        return {"loss": losses.avg, "acc": accs.avg}

    @torch.no_grad()
    def validate(self, val_loader, optimizer, epoch: int) -> dict:
        self.model.eval()
        losses = AverageMeter()
        all_preds = []
        all_targets = []

        for imgs, targets in val_loader:
            imgs = imgs.to(self.device, non_blocking=self.device.type == "cuda")
            targets = targets.to(self.device, non_blocking=self.device.type == "cuda")

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs = self.model(imgs)
                loss = self.criterion(outputs, targets)

            losses.update(loss.item(), imgs.size(0))
            all_preds.extend(outputs.argmax(dim=1).cpu().tolist())
            all_targets.extend(targets.cpu().tolist())

        metrics = calculate_metrics(all_targets, all_preds)
        val_acc = metrics["accuracy"]
        self.val_accs.append(val_acc)

        self.writer.add_scalar("val/loss", losses.avg, epoch)
        self.writer.add_scalar("val/acc", val_acc, epoch)
        self.logger.info(
            f"Finetune Val Loss: {losses.avg:.4f}, Val Acc: {val_acc:.4f}, F1: {metrics['f1']:.4f}"
        )

        is_best = val_acc >= self.best_acc
        if is_best:
            self.best_acc = val_acc

        save_checkpoint(
            {
                "epoch": epoch + 1,
                "state_dict": self.model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_acc": self.best_acc,
                "class_names": self.class_names,
                "config": self.config,
            },
            is_best,
            self.output_dir,
        )
        metrics["loss"] = losses.avg
        return metrics

    def on_fit_end(self) -> None:
        if self.train_losses and self.val_losses:
            vis_dir = os.path.join(os.path.dirname(self.output_dir), "visualizations")
            plot_training_curves(
                self.train_losses,
                self.val_losses,
                val_accs=self.val_accs,
                save_path=os.path.join(vis_dir, "finetune_curves.png"),
            )
        super().on_fit_end()
