import os
from typing import Optional, Sequence
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
import torch


def visualize_reconstruction(
    imgs: torch.Tensor,
    pred: torch.Tensor,
    mask: torch.Tensor,
    patch_size: int,
    save_path: Optional[str] = None,
    mean: Sequence[float] = (0.344, 0.380, 0.408),
    std: Sequence[float] = (0.203, 0.137, 0.116),
) -> None:
    """Save a 4-panel figure: Original, Masked, Predicted Patches, Combined Reconstruction."""
    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)

    img = imgs[0].detach().permute(1, 2, 0).cpu().numpy()
    img = np.clip(img * std_arr + mean_arr, 0.0, 1.0)

    h = w = int(pred.shape[1] ** 0.5)
    pred_img = pred[0].detach().cpu().reshape(h, w, patch_size, patch_size, 3)
    pred_img = (
        torch.einsum("hwpqc->hpwqc", pred_img)
        .reshape(h * patch_size, w * patch_size, 3)
        .numpy()
    )
    pred_img = np.clip(pred_img * std_arr + mean_arr, 0.0, 1.0)

    mask_img = mask[0].detach().cpu().reshape(h, w).numpy()
    mask_img = np.repeat(np.repeat(mask_img, patch_size, axis=0), patch_size, axis=1)
    mask_img = np.expand_dims(mask_img, -1)

    masked_img = img * (1.0 - mask_img)
    reconstructed_img = img * (1.0 - mask_img) + pred_img * mask_img

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    panels = [
        (img, "Original"),
        (masked_img, "Masked Input"),
        (pred_img, "Vim Decoder Prediction"),
        (reconstructed_img, "Reconstructed Result"),
    ]
    for ax, (panel, title) in zip(axes, panels):
        ax.imshow(panel)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()


def plot_tsne(
    features: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    save_path: Optional[str] = None,
) -> None:
    """Plot 2D t-SNE projection of encoder features."""
    n_samples = len(features)
    perplexity = min(30, max(2, (n_samples - 1) // 3))
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    features_2d = tsne.fit_transform(features)

    fig, ax = plt.subplots(figsize=(10, 8))
    for i, class_name in enumerate(class_names):
        idx = labels == i
        if np.any(idx):
            ax.scatter(
                features_2d[idx, 0], features_2d[idx, 1], label=class_name, alpha=0.65, s=16
            )

    ax.legend(loc="best", fontsize=8)
    ax.set_title("t-SNE Feature Embeddings (Vision Mamba Encoder)")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()


def plot_confusion_matrix(
    cm: np.ndarray, class_names: Sequence[str], save_path: str
) -> None:
    """Save normalized/raw confusion matrix plot."""
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(class_names, fontsize=8)

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if cm[i, j] > thresh else "black",
            )

    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    ax.set_title("EuroSAT Confusion Matrix (Vision Mamba)")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_curves(
    train_losses: Sequence[float],
    val_losses: Sequence[float],
    val_accs: Optional[Sequence[float]] = None,
    save_path: str = "curves.png",
) -> None:
    """Save training & validation loss/accuracy curves."""
    cols = 2 if val_accs is not None else 1
    fig, axes = plt.subplots(1, cols, figsize=(6 * cols, 4))
    if cols == 1:
        axes = [axes]

    epochs = np.arange(1, len(train_losses) + 1)
    axes[0].plot(epochs, train_losses, label="Train Loss")
    axes[0].plot(epochs, val_losses, label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curve")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    if val_accs is not None:
        axes[1].plot(epochs, val_accs, label="Val Accuracy", color="green")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_title("Validation Accuracy")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
