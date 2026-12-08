import argparse
import os
import torch
import yaml

from engine.pretrainer import Pretrainer
from losses.reconstruction_loss import MAELoss
from models.factory import build_vim_mae_from_config
from utils.checkpoint import load_checkpoint
from utils.dataset import EUROSAT_DEFAULT_MEAN, EUROSAT_DEFAULT_STD, get_dataloaders, get_datasets
from utils.seed import set_seed


def apply_cli_overrides(config: dict, args: argparse.Namespace) -> dict:
    if args.device:
        config["device"] = args.device
    if args.data_dir:
        config["dataset"]["path"] = args.data_dir
    if args.batch_size:
        config["dataset"]["batch_size"] = args.batch_size
    if args.epochs:
        config["pretrain"]["epochs"] = args.epochs
    if args.scan_mode:
        config["model"]["scan_mode"] = args.scan_mode
    return config


def main(args: argparse.Namespace) -> None:
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    config = apply_cli_overrides(config, args)
    set_seed(config["seed"])

    output_dir = os.path.join(
        config["output_dir"], config["experiment_name"], "pretrain"
    )
    os.makedirs(output_dir, exist_ok=True)

    ds_cfg = config["dataset"]
    train_ds, val_ds, _ = get_datasets(
        ds_cfg["path"],
        img_size=ds_cfg["image_size"],
        train_split=ds_cfg.get("train_split", 0.8),
        val_split=ds_cfg.get("val_split", 0.1),
        test_split=ds_cfg.get("test_split", 0.1),
        seed=config["seed"],
        mean=ds_cfg.get("mean", EUROSAT_DEFAULT_MEAN),
        std=ds_cfg.get("std", EUROSAT_DEFAULT_STD),
        augment_train=True,
    )
    train_loader, val_loader, _ = get_dataloaders(
        train_ds,
        val_ds,
        val_ds,
        batch_size=ds_cfg["batch_size"],
        num_workers=ds_cfg.get("num_workers", 4),
    )

    model = build_vim_mae_from_config(config)
    criterion = MAELoss(norm_pix_loss=config["model"].get("norm_pix_loss", True))

    param_groups = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=config["pretrain"]["base_lr"],
        betas=(0.9, 0.95),
        weight_decay=config["pretrain"]["weight_decay"],
    )

    trainer_config = {
        **config["pretrain"],
        "device": config.get("device", "auto"),
        "seed": config["seed"],
        "mask_ratio": config["model"]["mask_ratio"],
        "vis_freq": config["vis"]["save_freq"],
        "mean": ds_cfg.get("mean", EUROSAT_DEFAULT_MEAN),
        "std": ds_cfg.get("std", EUROSAT_DEFAULT_STD),
    }
    trainer = Pretrainer(model, criterion, trainer_config, output_dir)

    if args.resume:
        ckpt = load_checkpoint(model, optimizer=optimizer, filename=args.resume)
        trainer.start_epoch = ckpt.get("epoch", 0)
        trainer.best_metric = ckpt.get("best_loss", float("inf"))
        print(f"Resumed pre-training from epoch {trainer.start_epoch}")

    trainer.fit(train_loader, val_loader, optimizer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vision Mamba MAE Pre-training")
    parser.add_argument("--config", default="configs/config.yaml", help="path to config YAML")
    parser.add_argument("--resume", default=None, help="path to pretrain checkpoint to resume")
    parser.add_argument("--device", default=None, help="override compute device")
    parser.add_argument("--data-dir", default=None, help="override EuroSAT dataset directory")
    parser.add_argument("--batch-size", type=int, default=None, help="override batch size")
    parser.add_argument("--epochs", type=int, default=None, help="override number of epochs")
    parser.add_argument(
        "--scan-mode",
        choices=["bidirectional", "cross_scan"],
        default=None,
        help="override Mamba scan mode",
    )
    main(parser.parse_args())
