import os
import torch
from torch.utils.tensorboard import SummaryWriter

from utils.device import resolve_device
from utils.logger import setup_logger


class BaseTrainer:
    """Base trainer handling device resolution, logging, AMP scaler, and fit loop."""

    def __init__(self, model, config: dict, output_dir: str) -> None:
        self.model = model
        self.config = config
        self.output_dir = output_dir
        self.device = resolve_device(config.get("device", "auto"))
        self.model.to(self.device)

        self.use_amp = bool(config.get("amp", True)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.logger = setup_logger(output_dir)
        self.writer = SummaryWriter(log_dir=os.path.join(output_dir, "tensorboard"))

        self.start_epoch = 0
        self.best_metric = float("inf")
        self.train_losses = []
        self.val_losses = []

    def train_one_epoch(self, train_loader, optimizer, epoch: int) -> dict:
        raise NotImplementedError

    def validate(self, val_loader, optimizer, epoch: int) -> dict:
        raise NotImplementedError

    def on_fit_end(self) -> None:
        self.writer.close()

    def fit(self, train_loader, val_loader, optimizer, scheduler=None) -> None:
        epochs = self.config["epochs"]
        for epoch in range(self.start_epoch, epochs):
            self.logger.info(f"Epoch {epoch + 1}/{epochs} (device={self.device})")
            train_stats = self.train_one_epoch(train_loader, optimizer, epoch)
            val_stats = self.validate(val_loader, optimizer, epoch)

            if "loss" in train_stats:
                self.train_losses.append(train_stats["loss"])
            if "loss" in val_stats:
                self.val_losses.append(val_stats["loss"])

            if scheduler is not None:
                scheduler.step()

        self.on_fit_end()
