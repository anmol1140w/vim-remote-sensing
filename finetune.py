import argparse
import os
import torch
import torch.nn as nn
import yaml

from engine.finetuner import Finetuner
from models.classifier import VimClassifier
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
        config["finetune"]["epochs"] = args.epochs
    if args.freeze_encoder:
        config["finetune"]["freeze_encoder"] = True
    if args.scan_mode:
        config["model"]["scan_mode"] = args.scan_mode
    return config


def main(args: argparse.Namespace) -> None:
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    config = apply_cli_overrides(config, args)
    set_seed(config["seed"])

    output_dir = os.path.join(
        config["output_dir"], config["experiment_name"], "finetune"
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

    mae = build_vim_mae_from_config(config)
    if args.pretrained:
        load_checkpoint(mae, filename=args.pretrained)
        print(f"Loaded pre-trained Vim-MAE weights from {args.pretrained}")

    freeze_encoder = config["finetune"].get("freeze_encoder", False)
    model = VimClassifier(
        encoder=mae.encoder,
        num_classes=ds_cfg["num_classes"],
        pool_mode=config["model"].get("pool_mode", "mean"),
        freeze_encoder=freeze_encoder,
    )

    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config["finetune"]["base_lr"],
        weight_decay=config["finetune"]["weight_decay"],
    )

    finetune_config = {
        **config["finetune"],
        "device": config.get("device", "auto"),
    }
    trainer = Finetuner(
        model,
        criterion,
        finetune_config,
        output_dir,
        class_names=train_ds.classes,
    )
    trainer.fit(train_loader, val_loader, optimizer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vision Mamba MAE Fine-tuning")
    parser.add_argument("--config", default="configs/config.yaml", help="path to config YAML")
    parser.add_argument(
        "--pretrained",
        default=None,
        help="path to pre-trained Vim-MAE checkpoint (omit to train from scratch as baseline)",
    )
    parser.add_argument("--device", default=None, help="override compute device")
    parser.add_argument("--data-dir", default=None, help="override EuroSAT dataset directory")
    parser.add_argument("--batch-size", type=int, default=None, help="override batch size")
    parser.add_argument("--epochs", type=int, default=None, help="override number of epochs")
    parser.add_argument(
        "--freeze-encoder",
        action="store_true",
        help="freeze Vim encoder weights for linear probing",
    )
    parser.add_argument(
        "--scan-mode",
        choices=["bidirectional", "cross_scan"],
        default=None,
        help="override Mamba scan mode",
    )
    main(parser.parse_args())
