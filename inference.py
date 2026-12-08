import argparse
from PIL import Image
import torch
from torchvision import transforms
import yaml

from models.factory import build_classifier_from_config
from utils.checkpoint import load_checkpoint
from utils.dataset import EUROSAT_CLASSES, EUROSAT_DEFAULT_MEAN, EUROSAT_DEFAULT_STD
from utils.device import resolve_device


def main(args: argparse.Namespace) -> None:
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.device:
        config["device"] = args.device
    if args.scan_mode:
        config["model"]["scan_mode"] = args.scan_mode

    ds_cfg = config["dataset"]
    transform = transforms.Compose(
        [
            transforms.Resize((ds_cfg["image_size"], ds_cfg["image_size"])),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=list(ds_cfg.get("mean", EUROSAT_DEFAULT_MEAN)),
                std=list(ds_cfg.get("std", EUROSAT_DEFAULT_STD)),
            ),
        ]
    )

    img = Image.open(args.image).convert("RGB")
    img_tensor = transform(img).unsqueeze(0)

    model = build_classifier_from_config(config)
    ckpt = load_checkpoint(model, filename=args.checkpoint)
    class_names = ckpt.get("class_names") or EUROSAT_CLASSES

    device = resolve_device(config.get("device", "auto"))
    model.to(device)
    model.eval()

    with torch.no_grad():
        logits = model(img_tensor.to(device))
        probs = torch.softmax(logits, dim=1)
        pred_idx = int(probs.argmax(dim=1).item())
        confidence = float(probs[0, pred_idx].item())

    label = class_names[pred_idx] if pred_idx < len(class_names) else f"Class {pred_idx}"
    print(f"Prediction: {label} (index={pred_idx})")
    print(f"Confidence: {confidence:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vision Mamba Single-Image Inference")
    parser.add_argument("--config", default="configs/config.yaml", help="path to config YAML")
    parser.add_argument("--checkpoint", required=True, help="path to fine-tuned checkpoint")
    parser.add_argument("--image", required=True, help="path to input image")
    parser.add_argument("--device", default=None, help="override compute device")
    parser.add_argument(
        "--scan-mode",
        choices=["bidirectional", "cross_scan"],
        default=None,
        help="override Mamba scan mode",
    )
    main(parser.parse_args())
