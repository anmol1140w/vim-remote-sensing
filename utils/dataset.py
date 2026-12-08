import os
from typing import Optional, Sequence, Tuple
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

EUROSAT_CLASSES = [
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

EUROSAT_DEFAULT_MEAN = (0.344, 0.380, 0.408)
EUROSAT_DEFAULT_STD = (0.203, 0.137, 0.116)

_KAGGLE_CANDIDATE_PATHS = (
    "/kaggle/input/eurosat-dataset/EuroSAT",
    "/kaggle/input/eurosat-rgb/EuroSAT",
    "/kaggle/input/eurosat/EuroSAT",
)


class TransformSubset(Dataset):
    """Subset wrapper that applies an independent transform per split."""

    def __init__(self, base_dataset: datasets.ImageFolder, indices: Sequence[int], transform) -> None:
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.transform = transform
        self.classes = base_dataset.classes
        self.class_to_idx = base_dataset.class_to_idx

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        path, target = self.base_dataset.samples[self.indices[idx]]
        sample = self.base_dataset.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, target


def resolve_eurosat_dir(data_dir: str) -> str:
    """Resolve EuroSAT RGB directory locally or in Kaggle Notebooks."""
    candidates = [data_dir, os.path.join(data_dir, "EuroSAT"), *_KAGGLE_CANDIDATE_PATHS]
    for candidate in candidates:
        if os.path.isdir(candidate):
            subdirs = {
                entry.name
                for entry in os.scandir(candidate)
                if entry.is_dir() and not entry.name.startswith(".")
            }
            if set(EUROSAT_CLASSES).issubset(subdirs) or len(subdirs) >= 2:
                return candidate
    raise FileNotFoundError(
        f"EuroSAT dataset directory not found at '{data_dir}' or standard Kaggle paths. "
        "Run `python datasets/download_eurosat.py` to fetch `apollo2506/eurosat-dataset` from Kaggle."
    )


def get_datasets(
    data_dir: str,
    img_size: int = 64,
    train_split: float = 0.8,
    val_split: float = 0.1,
    test_split: float = 0.1,
    seed: int = 42,
    mean: Sequence[float] = EUROSAT_DEFAULT_MEAN,
    std: Sequence[float] = EUROSAT_DEFAULT_STD,
    augment_train: bool = True,
) -> Tuple[TransformSubset, TransformSubset, TransformSubset]:
    """Load EuroSAT ImageFolder and create stratified train / val / test splits."""
    if not np.isclose(train_split + val_split + test_split, 1.0, atol=1e-4):
        raise ValueError("train_split + val_split + test_split must sum to 1.0.")

    resolved_dir = resolve_eurosat_dir(data_dir)
    base_dataset = datasets.ImageFolder(root=resolved_dir)
    targets = np.array(base_dataset.targets)
    indices = np.arange(len(targets))

    holdout_ratio = val_split + test_split
    sss_train = StratifiedShuffleSplit(
        n_splits=1, test_size=holdout_ratio, random_state=seed
    )
    train_idx, holdout_idx = next(sss_train.split(indices, targets))

    val_fraction_of_holdout = val_split / holdout_ratio
    sss_val = StratifiedShuffleSplit(
        n_splits=1, test_size=1.0 - val_fraction_of_holdout, random_state=seed
    )
    rel_val_idx, rel_test_idx = next(
        sss_val.split(holdout_idx, targets[holdout_idx])
    )
    val_idx = holdout_idx[rel_val_idx]
    test_idx = holdout_idx[rel_test_idx]

    eval_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )

    if augment_train:
        train_transform = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=list(mean), std=list(std)),
            ]
        )
    else:
        train_transform = eval_transform

    return (
        TransformSubset(base_dataset, train_idx, train_transform),
        TransformSubset(base_dataset, val_idx, eval_transform),
        TransformSubset(base_dataset, test_idx, eval_transform),
    )


def get_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    batch_size: int = 64,
    num_workers: int = 4,
    pin_memory: Optional[bool] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyTorch DataLoaders for train, validation, and test datasets."""
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
