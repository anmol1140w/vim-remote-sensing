import os
import subprocess
import sys
import numpy as np
from PIL import Image
import yaml


def _create_synthetic_eurosat(root_dir: str, samples_per_class: int = 10) -> str:
    classes = [
        "AnnualCrop",
        "Forest",
        "HerbaceousVegetation",
        "Highway",
        "Industrial",
        "Pasture",
        "PermanentCrop",
        "Residential",
        "River",
        "SeaLake",
    ]
    rng = np.random.default_rng(42)
    for cls_idx, cls_name in enumerate(classes):
        cls_dir = os.path.join(root_dir, cls_name)
        os.makedirs(cls_dir, exist_ok=True)
        for sample_idx in range(samples_per_class):
            arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            arr[:, :, cls_idx % 3] = np.clip(arr[:, :, cls_idx % 3] // 2 + cls_idx * 12, 0, 255)
            img = Image.fromarray(arr)
            img.save(os.path.join(cls_dir, f"{cls_name}_{sample_idx}.jpg"))
    return os.path.join(root_dir, "Forest", "Forest_0.jpg")


def test_end_to_end_smoke_pipeline(tmp_path):
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir = str(tmp_path / "EuroSAT")
    sample_img = _create_synthetic_eurosat(data_dir, samples_per_class=10)

    output_dir = str(tmp_path / "outputs")
    cfg = {
        "seed": 42,
        "device": "cpu",
        "output_dir": output_dir,
        "experiment_name": "smoke_test",
        "dataset": {
            "name": "EuroSAT",
            "path": data_dir,
            "image_size": 32,
            "num_classes": 10,
            "train_split": 0.6,
            "val_split": 0.2,
            "test_split": 0.2,
            "batch_size": 8,
            "num_workers": 0,
            "mean": [0.344, 0.380, 0.408],
            "std": [0.203, 0.137, 0.116],
        },
        "model": {
            "patch_size": 8,
            "in_chans": 3,
            "embed_dim": 32,
            "depth": 2,
            "decoder_embed_dim": 16,
            "decoder_depth": 1,
            "d_state": 8,
            "d_conv": 4,
            "expand": 2,
            "scan_mode": "cross_scan",
            "mask_ratio": 0.75,
            "norm_pix_loss": True,
            "rms_norm": True,
            "drop_path": 0.0,
            "pool_mode": "mean",
        },
        "pretrain": {
            "epochs": 1,
            "warmup_epochs": 1,
            "base_lr": 0.001,
            "min_lr": 0.0001,
            "weight_decay": 0.01,
            "clip_grad": 1.0,
            "amp": False,
        },
        "finetune": {
            "epochs": 1,
            "warmup_epochs": 1,
            "base_lr": 0.001,
            "min_lr": 0.0001,
            "weight_decay": 0.01,
            "clip_grad": 1.0,
            "freeze_encoder": False,
            "amp": False,
        },
        "vis": {
            "save_freq": 1,
            "num_samples": 2,
            "tsne_samples": 20,
        },
    }
    cfg_path = str(tmp_path / "config.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f)

    subprocess.run(
        [sys.executable, "train_vim_mae.py", "--config", cfg_path],
        cwd=project_root,
        check=True,
    )
    pretrain_ckpt = os.path.join(output_dir, "smoke_test", "pretrain", "model_best.pth")
    assert os.path.isfile(pretrain_ckpt)
    assert os.path.isfile(
        os.path.join(output_dir, "smoke_test", "pretrain", "vis_epoch_0.png")
    )

    subprocess.run(
        [
            sys.executable,
            "finetune.py",
            "--config",
            cfg_path,
            "--pretrained",
            pretrain_ckpt,
        ],
        cwd=project_root,
        check=True,
    )
    finetune_ckpt = os.path.join(output_dir, "smoke_test", "finetune", "model_best.pth")
    assert os.path.isfile(finetune_ckpt)

    subprocess.run(
        [
            sys.executable,
            "evaluate.py",
            "--config",
            cfg_path,
            "--checkpoint",
            finetune_ckpt,
        ],
        cwd=project_root,
        check=True,
    )
    assert os.path.isfile(
        os.path.join(output_dir, "smoke_test", "visualizations", "confusion_matrix.png")
    )
    assert os.path.isfile(
        os.path.join(output_dir, "smoke_test", "visualizations", "tsne.png")
    )

    infer = subprocess.run(
        [
            sys.executable,
            "inference.py",
            "--config",
            cfg_path,
            "--checkpoint",
            finetune_ckpt,
            "--image",
            sample_img,
        ],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Prediction:" in infer.stdout
    assert "Confidence:" in infer.stdout
