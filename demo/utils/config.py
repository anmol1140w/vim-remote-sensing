import sys
from pathlib import Path
import yaml

DEMO_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = DEMO_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CHECKPOINT_PATH = REPO_ROOT / "outputs" / "vim_mae_eurosat_v1" / "finetune" / "model_best.pth"
HF_MODEL_ID = "ANMOL1140W/vim-remote-sensing"
HF_CKPT_FILENAME = "checkpoints/model_best.pth"
LABELS_PATH = DEMO_DIR / "labels.json"
EXAMPLES_DIR = DEMO_DIR / "examples"
CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"


def load_yaml_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


RAW_CONFIG = load_yaml_config()
_dataset = RAW_CONFIG["dataset"]
_model = RAW_CONFIG["model"]

MODEL_CONFIG = {
    "img_size": _dataset["image_size"],
    "patch_size": _model["patch_size"],
    "in_chans": _model["in_chans"],
    "embed_dim": _model["embed_dim"],
    "depth": _model["depth"],
    "d_state": _model.get("d_state", 16),
    "d_conv": _model.get("d_conv", 4),
    "expand": _model.get("expand", 2),
    "scan_mode": _model.get("scan_mode", "cross_scan"),
    "rms_norm": _model.get("rms_norm", True),
    "pool_mode": _model.get("pool_mode", "mean"),
    "num_classes": _dataset["num_classes"],
}

EUROSAT_MEAN = list(_dataset.get("mean", [0.344, 0.380, 0.408]))
EUROSAT_STD = list(_dataset.get("std", [0.203, 0.137, 0.116]))

EXAMPLE_IMAGES = {
    "AnnualCrop": EXAMPLES_DIR / "AnnualCrop_1.jpg",
    "Forest": EXAMPLES_DIR / "Forest_1.jpg",
    "HerbaceousVegetation": EXAMPLES_DIR / "HerbaceousVegetation_1.jpg",
    "Highway": EXAMPLES_DIR / "Highway_1.jpg",
    "Industrial": EXAMPLES_DIR / "Industrial_1.jpg",
    "Pasture": EXAMPLES_DIR / "Pasture_1.jpg",
    "PermanentCrop": EXAMPLES_DIR / "PermanentCrop_1.jpg",
    "Residential": EXAMPLES_DIR / "Residential_1.jpg",
    "River": EXAMPLES_DIR / "River_1.jpg",
    "SeaLake": EXAMPLES_DIR / "SeaLake_1.jpg",
}
