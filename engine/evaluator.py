import os
from typing import Sequence
import numpy as np
import torch
from tqdm import tqdm

from utils.metrics import calculate_metrics
from utils.visualization import plot_confusion_matrix, plot_tsne


class Evaluator:
    """Evaluator for fine-tuned Vision Mamba EuroSAT classifiers."""

    def __init__(self, model, config: dict, device: torch.device) -> None:
        self.model = model
        self.config = config
        self.device = device
        self.model.to(device)
        self.model.eval()

    @torch.no_grad()
    def evaluate(self, test_loader, class_names: Sequence[str]) -> dict:
        self.model.eval()
        all_preds = []
        all_targets = []
        all_features = []

        for imgs, targets in tqdm(test_loader, desc="Evaluating"):
            imgs = imgs.to(self.device)
            outputs = self.model(imgs)
            preds = outputs.argmax(dim=1)
            features = self.model.forward_features(imgs)

            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.tolist())
            all_features.append(features.cpu().numpy())

        metrics = calculate_metrics(all_targets, all_preds)
        features = np.concatenate(all_features, axis=0)
        targets_arr = np.asarray(all_targets)

        vis_dir = os.path.join(
            self.config["output_dir"],
            self.config["experiment_name"],
            "visualizations",
        )
        os.makedirs(vis_dir, exist_ok=True)

        plot_confusion_matrix(
            metrics["confusion_matrix"],
            class_names,
            save_path=os.path.join(vis_dir, "confusion_matrix.png"),
        )

        max_tsne = self.config.get("vis", {}).get("tsne_samples", 1000)
        if len(features) > max_tsne:
            rng = np.random.default_rng(self.config.get("seed", 42))
            idx = rng.choice(len(features), max_tsne, replace=False)
            features = features[idx]
            targets_arr = targets_arr[idx]

        if len(features) >= 3:
            plot_tsne(
                features,
                targets_arr,
                class_names,
                save_path=os.path.join(vis_dir, "tsne.png"),
            )

        return metrics
