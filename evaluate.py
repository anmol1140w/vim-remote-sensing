import argparse
import yaml

from engine.evaluator import Evaluator
from models.factory import build_classifier_from_config
from utils.checkpoint import load_checkpoint
from utils.dataset import EUROSAT_DEFAULT_MEAN, EUROSAT_DEFAULT_STD, get_dataloaders, get_datasets
from utils.device import resolve_device
from utils.seed import set_seed


def main(args: argparse.Namespace) -> None:
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.device:
        config["device"] = args.device
    if args.data_dir:
        config["dataset"]["path"] = args.data_dir
    if args.scan_mode:
        config["model"]["scan_mode"] = args.scan_mode

    set_seed(config["seed"])

    ds_cfg = config["dataset"]
    _, _, test_ds = get_datasets(
        ds_cfg["path"],
        img_size=ds_cfg["image_size"],
        train_split=ds_cfg.get("train_split", 0.8),
        val_split=ds_cfg.get("val_split", 0.1),
        test_split=ds_cfg.get("test_split", 0.1),
        seed=config["seed"],
        mean=ds_cfg.get("mean", EUROSAT_DEFAULT_MEAN),
        std=ds_cfg.get("std", EUROSAT_DEFAULT_STD),
        augment_train=False,
    )
    _, _, test_loader = get_dataloaders(
        test_ds,
        test_ds,
        test_ds,
        batch_size=ds_cfg["batch_size"],
        num_workers=ds_cfg.get("num_workers", 4),
    )

    model = build_classifier_from_config(config)
    ckpt = load_checkpoint(model, filename=args.checkpoint)
    print(f"Loaded checkpoint from {args.checkpoint}")

    device = resolve_device(config.get("device", "auto"))
    evaluator = Evaluator(model, config, device)

    class_names = (
        ckpt.get("class_names")
        or getattr(test_ds, "classes", None)
        or [f"class_{i}" for i in range(ds_cfg["num_classes"])]
    )
    metrics = evaluator.evaluate(test_loader, class_names)

    print("\nEvaluation Results (Test Split):")
    for key, value in metrics.items():
        if key != "confusion_matrix":
            print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vision Mamba Classifier Evaluation")
    parser.add_argument("--config", default="configs/config.yaml", help="path to config YAML")
    parser.add_argument("--checkpoint", required=True, help="path to fine-tuned checkpoint")
    parser.add_argument("--device", default=None, help="override compute device")
    parser.add_argument("--data-dir", default=None, help="override EuroSAT dataset directory")
    parser.add_argument(
        "--scan-mode",
        choices=["bidirectional", "cross_scan"],
        default=None,
        help="override Mamba scan mode",
    )
    main(parser.parse_args())
