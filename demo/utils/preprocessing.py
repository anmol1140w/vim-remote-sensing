from PIL import Image
from torchvision import transforms

from .config import EUROSAT_MEAN, EUROSAT_STD, MODEL_CONFIG


def get_transform() -> transforms.Compose:
    size = MODEL_CONFIG["img_size"]
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=EUROSAT_MEAN, std=EUROSAT_STD),
        ]
    )


def preprocess_image(image: Image.Image) -> Image.Image:
    """Ensure image is RGB and ready for the transform pipeline."""
    if image.mode != "RGB":
        return image.convert("RGB")
    return image
