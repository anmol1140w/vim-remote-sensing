# Vision Mamba Masked Autoencoder (Vim-MAE) for Remote Sensing

Self-supervised **Masked Autoencoder with Vision Mamba (Vim / SatMamba)** in PyTorch for remote sensing representation learning and land-cover classification on the **EuroSAT RGB** dataset — designed as the State Space Model (SSM) counterpart to [`anmol1140w/mae-remote-sensing`](https://github.com/anmol1140w/mae-remote-sensing).

- **Hugging Face Model & Weights:** [`ANMOL1140W/vim-remote-sensing`](https://huggingface.co/ANMOL1140W/vim-remote-sensing)
- **Hugging Face Live Demo Space:** [`ANMOL1140W/vim-remote-sensing`](https://huggingface.co/spaces/ANMOL1140W/vim-remote-sensing)
- **Local Streamlit Demo App:** [`demo/app.py`](demo/app.py) (Streamlit UI; auto-downloads weights from Hugging Face if not present locally)

---

## Research Background

Standard Vision Transformer (ViT) MAEs incur $O(N^2)$ attention complexity and rely on permutation-invariant token shuffling. Adapting Masked Autoencoders to **Vision Mamba** brings $O(N)$ linear sequence scaling while requiring spatial-order-aware masking and multi-directional scanning:

1. **Bidirectional SSMs (Vim, [arXiv:2401.09417](https://arxiv.org/abs/2401.09417)):** Independent forward and backward selective state space branches (`BidirectionalMamba`) capture global 2D context in linear time.
2. **Spatial-Order-Preserving Masking & 4-Way Cross-Scan (SatMamba, [arXiv:2502.00435](https://arxiv.org/abs/2502.00435)):** Instead of shuffling visible patches randomly, `random_masking_spatial` sorts kept patch indices in row-major order and tracks row-major $\leftrightarrow$ column-major permutations (`row_2_col_idx`, `col_2_row_idx`) so both `"bidirectional"` (2-way) and `"cross_scan"` (4-way) encoders preserve spatial structure before the decoder unshuffles learnable mask tokens back onto the full grid.
3. **Hardware-Portable Execution:** Includes a pure-PyTorch selective scan fallback that runs on CPU, Intel XPU, Apple MPS, and CUDA, and automatically dispatches to `mamba_ssm` + `causal_conv1d` CUDA kernels when installed on NVIDIA GPUs (Kaggle / RunPod).

---

## Repository Structure

```text
vim-remote-sensing/
├── configs/
│   └── config.yaml              # EuroSAT 64x64 Vim-MAE hyperparameters
├── datasets/
│   ├── README.md                # Kaggle EuroSAT setup & layout
│   └── download_eurosat.py      # Automatic download from Kaggle (apollo2506/eurosat-dataset)
├── engine/
│   ├── trainer.py               # BaseTrainer (auto device + CUDA AMP)
│   ├── pretrainer.py            # Self-supervised Vim-MAE pre-training + reconstruction vis
│   ├── finetuner.py             # Downstream classification fine-tuning / linear probing
│   └── evaluator.py             # Test metrics, confusion matrix, and t-SNE embeddings
├── losses/
│   └── reconstruction_loss.py   # Patch-normalized MSE loss on masked patches
├── models/
│   ├── patch_embedding.py       # 2D PatchEmbedding
│   ├── pos_embed.py             # 2D sin-cos positional embeddings
│   ├── masking.py               # Spatial-order-preserving masking & grid permutations
│   ├── ssm_block.py             # BidirectionalMamba, VimBlock (2-way), CrossScanVimBlock (4-way)
│   ├── encoder.py               # VimEncoder
│   ├── decoder.py               # VimDecoder
│   ├── vim_mae.py               # MaskedAutoencoderVim
│   ├── classifier.py            # VimClassifier (mean/cls pooling, freeze_encoder)
│   └── factory.py               # Config-driven model builders
├── optim/
│   └── scheduler.py             # Linear warmup + cosine annealing LR
├── utils/
│   ├── checkpoint.py            # Checkpoint save/load
│   ├── dataset.py               # Stratified 80/10/10 EuroSAT splits + Kaggle auto-detection
│   ├── device.py                # Auto device resolution (CUDA/XPU/MPS/CPU)
│   ├── logger.py                # File + console logger
│   ├── metrics.py               # Accuracy, macro P/R/F1, confusion matrix
│   ├── seed.py                  # Reproducibility helpers
│   └── visualization.py         # Reconstructions, training curves, confusion matrix, t-SNE
├── tests/
│   ├── test_models.py           # Unit tests for SSM, masking, 2-way & 4-way models
│   └── test_pipeline.py         # End-to-end smoke test (pretrain -> finetune -> eval -> infer)
├── train_vim_mae.py             # Self-supervised pre-training script
├── finetune.py                  # Fine-tuning / linear-probing / scratch-baseline script
├── evaluate.py                  # Test-set evaluation + t-SNE + confusion matrix
├── inference.py                 # Single-image inference with class label output
├── requirements.txt             # Portable dependencies (CPU/XPU/MPS/CUDA)
└── requirements-cuda.txt        # Optional CUDA kernels (mamba-ssm, causal-conv1d)
```

---

## Dataset Setup (Kaggle EuroSAT RGB)

This project uses the exact same **EuroSAT RGB** dataset as `mae-remote-sensing` (27,000 Sentinel-2 `64x64` RGB images across 10 land-cover classes), fetched from Kaggle: **[`apollo2506/eurosat-dataset`](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset)**.

```bash
python datasets/download_eurosat.py
```

When running in a Kaggle Notebook with `apollo2506/eurosat-dataset` attached, `utils/dataset.py` automatically resolves `/kaggle/input/eurosat-dataset/EuroSAT`.

---

## Installation

```bash
git clone https://github.com/anmol1140w/vim-remote-sensing.git
cd vim-remote-sensing
pip install -r requirements.txt
```

Optional fast CUDA kernels on NVIDIA GPUs (Kaggle / RunPod / Colab):

```bash
pip install -r requirements-cuda.txt --no-build-isolation
```

---

## Usage

### 1. Pre-training Vision Mamba MAE

```bash
python train_vim_mae.py --config configs/config.yaml
```

You can switch between 4-way SatMamba cross-scan and 2-way Vim bidirectional scan via `--scan-mode cross_scan` or `--scan-mode bidirectional`.

### 2. Fine-tuning (and Baselines)

Fine-tune from a pre-trained Vim-MAE encoder:

```bash
python finetune.py \
  --config configs/config.yaml \
  --pretrained outputs/vim_mae_eurosat_v1/pretrain/model_best.pth
```

Train supervised from scratch (baseline comparison) by omitting `--pretrained`, or run linear probing with `--freeze-encoder`.

### 3. Evaluation

```bash
python evaluate.py \
  --config configs/config.yaml \
  --checkpoint outputs/vim_mae_eurosat_v1/finetune/model_best.pth
```

Outputs Accuracy, Macro Precision/Recall/F1, `confusion_matrix.png`, and `tsne.png` under `outputs/vim_mae_eurosat_v1/visualizations/`.

### 4. Single-Image Inference & Streamlit Demo

```bash
python inference.py \
  --config configs/config.yaml \
  --checkpoint outputs/vim_mae_eurosat_v1/finetune/model_best.pth \
  --image path/to/eurosat_sample.jpg
```

To launch the interactive Streamlit demo (auto-loads local weights or downloads from [`ANMOL1140W/vim-remote-sensing`](https://huggingface.co/ANMOL1140W/vim-remote-sensing)):

```bash
pip install -r demo/requirements.txt
streamlit run demo/app.py
```

---

## Results (EuroSAT RGB, RunPod RTX 3070)

Trained for **100 pre-training epochs** (`batch_size=128`, `scan_mode=cross_scan`) followed by **50 fine-tuning epochs** (`batch_size=64`) and evaluated on the stratified held-out **2,700-image test split**:

| Stage | Metric | Start | Best | Final |
| --- | --- | --- | --- | --- |
| Pre-training (`100` epochs) | Val Loss | `2.3006` (ep 1) | **`0.4067`** (ep 98) | `0.4072` |
| Fine-tuning (`50` epochs) | Val Accuracy | `84.67%` (ep 1) | **`98.22%`** (ep 48) | `98.15%` |
| Fine-tuning (`50` epochs) | Val Loss | `0.4279` (ep 1) | **`0.0736`** (ep 37) | `0.0840` |
| Fine-tuning (`50` epochs) | Val Macro F1 | `0.8361` (ep 1) | **`0.9818`** (ep 48) | `0.9810` |
| **Test Split (`2,700` images)** | **Accuracy / P / R / F1** | — | **`97.56%`** (`0.9751` / `0.9748` / **`0.9749`**) | — |

### Comparison vs. `mae-remote-sensing` (ViT-MAE Baseline)

| Metric | `mae-remote-sensing` (ViT-MAE) | `vim-remote-sensing` (Vim-MAE `cross_scan`) |
| --- | --- | --- |
| Total / Encoder Params | `1.46M` / `1.23M` | `5.27M` / `4.57M` |
| Complexity | $O(N^2)$ Self-Attention | $O(N)$ 4-Way Selective SSM |
| Fine-tune Start Val Acc (Ep 1) | `64.78%` | **`84.67%`** |
| **Best Fine-tune Val Accuracy** | `95.04%` (Ep 36) | **`98.22%` (Ep 48, +3.18 pts)** |
| Best Fine-tune Val Loss | `0.2034` | **`0.0736`** |
| Test Accuracy / Macro F1 | — | **`97.56%` / `0.9749`** |

*(Note: `mae-remote-sensing` used ImageNet normalization and unstratified `random_split` without flip augmentations, whereas `vim-remote-sensing` uses EuroSAT RGB normalization, stratified 80/10/10 splits, and H/V flip augmentations.)*

### Pre-training & Fine-tuning Curves

![Pre-training Loss](outputs/vim_mae_eurosat_v1/visualizations/pretrain_loss.png)

![Fine-tuning Curves](outputs/vim_mae_eurosat_v1/visualizations/finetune_curves.png)

### Masked Patch Reconstruction (Epoch 90)

![Reconstruction Epoch 90](outputs/vim_mae_eurosat_v1/pretrain/vis_epoch_90.png)

### Test Confusion Matrix & t-SNE Embeddings

![Confusion Matrix](outputs/vim_mae_eurosat_v1/visualizations/confusion_matrix.png)

![t-SNE Embeddings](outputs/vim_mae_eurosat_v1/visualizations/tsne.png)

Training logs are saved in [pretrain/train.log](outputs/vim_mae_eurosat_v1/pretrain/train.log) and [finetune/train.log](outputs/vim_mae_eurosat_v1/finetune/train.log).

---

## Testing

```bash
pytest -v
```

---

## References

- **[1]** Zhu, L., Liao, B., Zhang, Q., Wang, X., Liu, W., & Wang, X. (2024). *Vision Mamba: Efficient Visual Representation Learning with Bidirectional State Space Model*. ICML 2024. [arXiv:2401.09417](https://arxiv.org/abs/2401.09417) | [hustvl/Vim](https://github.com/hustvl/Vim)
- **[2]** Man Duc, C., & Fukui, H. (2025). *SatMamba: Development of Foundation Models for Remote Sensing Imagery Using State Space Models*. [arXiv:2502.00435](https://arxiv.org/abs/2502.00435) | [mdchuc/HRSFM](https://github.com/mdchuc/HRSFM)
- **[3]** Chen, K., Chen, B., Liu, C., Li, W., Zou, Z., & Shi, Z. (2024). *RSMamba: Remote Sensing Image Classification with State Space Model*. [arXiv:2403.19654](https://arxiv.org/abs/2403.19654)
- **[4]** He, K., et al. (2022). *Masked Autoencoders Are Scalable Vision Learners*. CVPR 2022. [arXiv:2111.06377](https://arxiv.org/abs/2111.06377)
- **[5]** EuroSAT RGB Dataset on Kaggle: [apollo2506/eurosat-dataset](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset)
- **[6]** Baseline ViT-MAE implementation: [anmol1140w/mae-remote-sensing](https://github.com/anmol1140w/mae-remote-sensing)
