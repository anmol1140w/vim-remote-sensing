import json
from pathlib import Path


def load_labels(labels_path: Path) -> dict[int, str]:
    """Load class index -> label mapping from labels.json."""
    with open(labels_path, encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}
