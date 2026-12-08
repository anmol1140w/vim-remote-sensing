# Dataset Setup (Kaggle EuroSAT RGB)

This project uses the exact same **EuroSAT RGB** benchmark as [`mae-remote-sensing`](https://github.com/anmol1140w/mae-remote-sensing), sourced directly from Kaggle: **[`apollo2506/eurosat-dataset`](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset)**.

## Option 1: Automatic Download via KaggleHub / Kaggle CLI

```bash
python datasets/download_eurosat.py
```

By default, this downloads `apollo2506/eurosat-dataset` via `kagglehub` (falling back to `kaggle datasets download` if needed) and links the `EuroSAT/` RGB folder to `datasets/EuroSAT/`. Pass `--copy` if you prefer copying the files instead of symlinking.

## Option 2: Kaggle Notebooks

When running directly inside a Kaggle Notebook with `apollo2506/eurosat-dataset` attached as an input dataset, `utils/dataset.py` automatically detects `/kaggle/input/eurosat-dataset/EuroSAT` if `datasets/EuroSAT` is not present locally.

## Expected Directory Layout

```text
datasets/
└── EuroSAT/
    ├── AnnualCrop/
    ├── Forest/
    ├── HerbaceousVegetation/
    ├── Highway/
    ├── Industrial/
    ├── Pasture/
    ├── PermanentCrop/
    ├── Residential/
    ├── River/
    └── SeaLake/
```

## Dataset Summary

- **Images:** 27,000 Sentinel-2 RGB `.jpg` patches (`64 x 64`)
- **Classes:** 10 land-use / land-cover classes
- **Splits:** Stratified 80% train / 10% validation / 10% test (`seed: 42`)
- **Normalization:** Mean `[0.344, 0.380, 0.408]`, Std `[0.203, 0.137, 0.116]`
