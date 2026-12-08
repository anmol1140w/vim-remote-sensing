from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from models.classifier import VimClassifier
from models.factory import build_classifier_from_config

from .checkpoint import load_checkpoint
from .config import CHECKPOINT_PATH, HF_CKPT_FILENAME, HF_MODEL_ID, RAW_CONFIG
from .preprocessing import get_transform, preprocess_image


@dataclass
class PredictionResult:
    predicted_class: str
    predicted_index: int
    confidence: float
    top_k: list[tuple[str, float]]


def build_classifier() -> VimClassifier:
    return build_classifier_from_config(RAW_CONFIG, freeze_encoder=False)


def _resolve_checkpoint(checkpoint_path: Path | None) -> Path:
    path = checkpoint_path or CHECKPOINT_PATH
    if path.exists():
        return path
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=HF_MODEL_ID, filename=HF_CKPT_FILENAME))


def load_model(checkpoint_path: Path | None = None) -> VimClassifier:
    """Build the Vision Mamba classifier and load weights from local disk or HF Hub."""
    path = _resolve_checkpoint(checkpoint_path)

    device = torch.device("cpu")
    model = build_classifier()
    load_checkpoint(model, str(path), device=device)
    model.to(device)
    model.eval()
    return model


def predict(
    model: VimClassifier,
    image: Image.Image,
    labels: dict[int, str],
    top_k: int = 5,
) -> PredictionResult:
    """Run a single forward pass and return ranked class probabilities."""
    transform = get_transform()
    image = preprocess_image(image)
    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    k = min(top_k, len(labels))
    values, indices = torch.topk(probabilities, k=k)

    ranked = [
        (labels[int(idx.item())], float(prob.item()))
        for prob, idx in zip(values, indices)
    ]
    predicted_index = int(indices[0].item())
    predicted_class = labels[predicted_index]
    confidence = float(probabilities[predicted_index].item())

    return PredictionResult(
        predicted_class=predicted_class,
        predicted_index=predicted_index,
        confidence=confidence,
        top_k=ranked,
    )
