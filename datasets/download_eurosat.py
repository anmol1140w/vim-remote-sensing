import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from typing import Optional

EUROSAT_CLASSES = {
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
}


def _contains_rgb_images(root: str) -> bool:
    sample_dir = os.path.join(root, "AnnualCrop")
    if not os.path.isdir(sample_dir):
        return False
    return any(
        name.lower().endswith((".jpg", ".jpeg", ".png"))
        for name in os.listdir(sample_dir)
    )


def find_eurosat_rgb_root(search_root: str) -> Optional[str]:
    """Walk downloaded Kaggle folder to locate the 10-class EuroSAT RGB (.jpg) directory."""
    candidates = []
    for root, dirs, _ in os.walk(search_root):
        if EUROSAT_CLASSES.issubset(set(dirs)):
            candidates.append(root)

    # Prefer directories that actually hold RGB (.jpg/.png) images (not EuroSATallBands .tif).
    rgb_candidates = [c for c in candidates if _contains_rgb_images(c)]
    for c in rgb_candidates:
        if os.path.basename(c) == "EuroSAT":
            return c
    if rgb_candidates:
        return rgb_candidates[0]
    return candidates[0] if candidates else None


def download_via_kagglehub(slug: str) -> str:
    import kagglehub

    return kagglehub.dataset_download(slug)


def download_via_kaggle_cli(slug: str, cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", slug, "-p", cache_dir],
        check=True,
    )
    for name in os.listdir(cache_dir):
        if name.endswith(".zip"):
            zip_path = os.path.join(cache_dir, name)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(cache_dir)
    return cache_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download EuroSAT RGB dataset from Kaggle (apollo2506/eurosat-dataset)."
    )
    parser.add_argument(
        "--slug",
        default="apollo2506/eurosat-dataset",
        help="Kaggle dataset slug (default: apollo2506/eurosat-dataset)",
    )
    parser.add_argument(
        "--target-dir",
        default="datasets/EuroSAT",
        help="Target directory for the 10 EuroSAT RGB class folders",
    )
    parser.add_argument(
        "--method",
        choices=["auto", "kagglehub", "cli"],
        default="auto",
        help="Download backend: kagglehub, kaggle CLI, or auto",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy files into target-dir instead of creating a symlink",
    )
    args = parser.parse_args()

    target_dir = os.path.abspath(args.target_dir)
    if find_eurosat_rgb_root(target_dir) == target_dir and _contains_rgb_images(target_dir):
        print(f"EuroSAT RGB dataset already present at: {target_dir}")
        return

    downloaded_root = None
    if args.method in ("auto", "kagglehub"):
        try:
            print(f"Downloading '{args.slug}' via kagglehub...")
            downloaded_root = download_via_kagglehub(args.slug)
        except Exception as exc:
            if args.method == "kagglehub":
                raise
            print(f"kagglehub download failed ({exc}); falling back to kaggle CLI...")

    if downloaded_root is None:
        cache_dir = os.path.join(os.path.dirname(target_dir), "_kaggle_cache")
        print(f"Downloading '{args.slug}' via Kaggle CLI...")
        downloaded_root = download_via_kaggle_cli(args.slug, cache_dir)

    rgb_root = find_eurosat_rgb_root(downloaded_root)
    if rgb_root is None:
        print(
            f"Could not locate 10 EuroSAT class folders inside '{downloaded_root}'.",
            file=sys.stderr,
        )
        sys.exit(1)

    os.makedirs(os.path.dirname(target_dir), exist_ok=True)
    if os.path.islink(target_dir) or os.path.exists(target_dir):
        if os.path.islink(target_dir):
            os.unlink(target_dir)
        else:
            shutil.rmtree(target_dir)

    if args.copy:
        shutil.copytree(rgb_root, target_dir)
        print(f"Copied EuroSAT RGB dataset to: {target_dir}")
    else:
        os.symlink(rgb_root, target_dir)
        print(f"Linked EuroSAT RGB dataset: {target_dir} -> {rgb_root}")


if __name__ == "__main__":
    main()
