# Eye-Tracking Based Deepfake Detection

**CMPE 490 Senior Project — TED University, Spring 2026**
Umutcan Okumuş · Advisor: Tolga Kurtuluş Çapın

## Overview

This repository implements an eye-tracking based deepfake detection system.
The core hypothesis: human observers gaze differently at real vs. AI-generated
faces, and these gaze patterns can be used as a generator-agnostic classifier.

**Main contribution:** A hybrid model that fuses human observer gaze features
with ViT image embeddings via concatenation or cross-attention, evaluated with
GroupKFold cross-validation to prevent participant identity leakage.

---

## Project Structure

```
CLAUDECMPE490/
├── configs/
│   └── config.yaml            # All hyperparameters — no hardcoded values
├── data/
│   ├── raw/                   # Raw gaze CSVs, calibration data
│   ├── processed/             # Fixations, AOI labels, features
│   └── stimuli/               # Face images (real/, gan_fake/, diffusion_fake/)
├── models/
│   ├── baselines/             # SVM, RF, LSTM, ViT checkpoints + results
│   └── checkpoints/           # Hybrid model checkpoints
├── results/
│   ├── figures/               # All publication figures (PNG + PDF)
│   ├── cross_generator/       # Cross-generator test results
│   └── statistical_tests/     # Mann-Whitney U tables
├── experiments/
│   └── mlruns/                # MLflow experiment tracking
├── src/
│   ├── data/
│   │   ├── download.py        # B2  Download FFHQ + Cartella fixation CSVs
│   │   ├── validate.py        # B2  Data integrity checks
│   │   ├── generate_stylegan.py  # B3  StyleGAN3 image generation
│   │   ├── calibration_filter.py # B7  Calibration quality & drift correction
│   │   └── augmentation.py   # B8  Gaze data augmentation
│   ├── features/
│   │   ├── fixation_extraction.py # B4  IVT + I-DT fixation detection
│   │   ├── aoi_labeling.py   # B5  MediaPipe Face Mesh AOI mapping
│   │   └── gaze_features.py  # B6  Full gaze feature vector extraction
│   ├── models/
│   │   ├── baseline_classical.py  # B9  SVM + Random Forest
│   │   ├── baseline_lstm.py  # B10 Bidirectional LSTM
│   │   ├── baseline_vit.py   # B11 ViT-B/16 image-only baseline
│   │   ├── hybrid_model.py   # B12 Hybrid fusion (concat + cross-attention)
│   │   └── train.py          # B13 Unified training entry point
│   ├── evaluation/
│   │   ├── cross_validation.py    # B14 GroupKFold + LOSO CV
│   │   ├── metrics.py        # B15 AUC, F1, bootstrap CI, per-generator
│   │   ├── cross_generator.py     # B16 Cross-generator generalization test
│   │   └── statistical_tests.py   # B19 Mann-Whitney U, FDR, effect sizes
│   ├── visualization/
│   │   ├── heatmaps.py       # B17 Gaussian KDE gaze heatmaps
│   │   ├── embeddings.py     # B18 t-SNE / UMAP embedding plots
│   │   └── figures.py        # B22 Master figure generation script
│   └── utils.py              # Shared utilities (seed, config, logging)
├── tests/
│   ├── conftest.py            # Shared pytest fixtures
│   ├── test_features.py       # B21 Unit tests: fixation + feature extraction
│   ├── test_models.py         # B21 Unit tests: model forward passes + CV
│   └── test_data.py           # B21 Unit tests: calibration, augmentation, metrics
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd CLAUDECMPE490

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Kaggle API for FFHQ download
#    Place your kaggle.json at ~/.kaggle/kaggle.json
```

**GPU recommended** for ViT and hybrid model training. The code automatically
selects CUDA > MPS > CPU.

---

## Quickstart

### Step 1 — Download data

```bash
# Download Cartella et al. (2024) fixation CSVs + FFHQ thumbnail samples
python src/data/download.py --config configs/config.yaml --target all

# Full FFHQ via Kaggle (requires API key)
python src/data/download.py --config configs/config.yaml --target ffhq_kaggle
```

### Step 2 — Generate StyleGAN3 fakes

```bash
# Requires NVIDIA StyleGAN3 repo cloned to ./stylegan3/
# and pretrained weights at models/stylegan3-r-ffhq-1024x1024.pkl
python src/data/generate_stylegan.py --config configs/config.yaml
```

### Step 3 — Validate data integrity

```bash
python src/data/validate.py --config configs/config.yaml
```

### Step 4 — Process gaze data (after eye-tracking experiment)

```bash
# 4a. Filter by calibration quality
python src/data/calibration_filter.py \
    --config configs/config.yaml \
    --calibration data/raw/calibration.csv \
    --gaze data/raw/gaze.csv

# 4b. Extract fixations from raw gaze
python src/features/fixation_extraction.py \
    --config configs/config.yaml \
    --input data/processed/gaze_filtered.csv \
    --output data/processed/fixations.csv

# 4c. Label fixations with AOI regions
python src/features/aoi_labeling.py \
    --config configs/config.yaml \
    --fixations data/processed/fixations.csv \
    --image-dir data/stimuli/

# 4d. Extract gaze features
python src/features/gaze_features.py \
    --config configs/config.yaml \
    --fixations data/processed/fixations_aoi.csv \
    --labels data/processed/image_labels.csv \
    --output data/processed/gaze_features

# 4e. (Optional) Augment gaze data
python src/data/augmentation.py \
    --config configs/config.yaml \
    --fixations data/processed/fixations_aoi.csv
```

### Step 5 — Train models

```bash
# All models (SVM, RF, LSTM, ViT, Hybrid)
python src/models/train.py --config configs/config.yaml --model all \
    --features data/processed/gaze_features.csv \
    --fixations data/processed/fixations_aoi.csv \
    --labels data/processed/image_labels.csv \
    --image-dir data/stimuli/

# Single model
python src/models/train.py --config configs/config.yaml --model hybrid \
    --features data/processed/gaze_features.csv \
    --labels data/processed/image_labels.csv \
    --image-dir data/stimuli/
```

### Step 6 — Evaluate

```bash
# Cross-generator generalization test (GAN→Diffusion, Diffusion→GAN)
python src/evaluation/cross_generator.py \
    --config configs/config.yaml \
    --features data/processed/gaze_features.csv \
    --models svm rf \
    --output results/cross_generator/

# Statistical significance tests (Mann-Whitney U, FDR)
python src/evaluation/statistical_tests.py \
    --config configs/config.yaml \
    --features data/processed/gaze_features.csv \
    --output-dir results/statistical_tests/
```

### Step 7 — Generate all paper figures

```bash
python src/visualization/figures.py \
    --config configs/config.yaml \
    --results-dir results/ \
    --output results/figures/ \
    --features data/processed/gaze_features.csv \
    --labels data/processed/image_labels.csv \
    --fixations data/processed/fixations_aoi.csv \
    --image-dir data/stimuli/ \
    --checkpoint models/checkpoints/hybrid_fold0_best.pth

# Individual figure scripts
python src/visualization/heatmaps.py \
    --config configs/config.yaml \
    --fixations data/processed/fixations_aoi.csv \
    --labels data/processed/image_labels.csv \
    --image-dir data/stimuli/

python src/visualization/embeddings.py \
    --config configs/config.yaml \
    --features data/processed/gaze_features.csv \
    --labels data/processed/image_labels.csv \
    --image-dir data/stimuli/ \
    --checkpoint models/checkpoints/hybrid_fold0_best.pth
```

### Step 8 — Run tests

```bash
# All tests
pytest tests/ -v

# With coverage report
pytest tests/ -v --cov=src --cov-report=term-missing

# Specific test file
pytest tests/test_features.py -v
pytest tests/test_models.py -v
pytest tests/test_data.py -v
```

---

## Configuration

All parameters live in `configs/config.yaml`. Key settings:

| Section | Key | Default | Description |
|---------|-----|---------|-------------|
| `project` | `seed` | `42` | Global random seed |
| `gaze` | `fixation_algorithm` | `ivt` | `ivt`, `idt`, or `both` |
| `gaze` | `ivt_velocity_threshold` | `30.0` | deg/s |
| `gaze` | `max_calibration_error_deg` | `1.0` | Participant exclusion threshold |
| `model` | `fusion_method` | `concat` | `concat` or `cross_attention` |
| `model` | `vit_freeze_layers` | `8` | Frozen ViT transformer blocks |
| `training` | `learning_rate` | `1e-4` | AdamW learning rate |
| `training` | `early_stopping_patience` | `10` | Epochs without val improvement |
| `cross_validation` | `n_splits` | `5` | GroupKFold folds |
| `cross_validation` | `method` | `group_kfold` | `group_kfold` or `loso` |

**Critical:** `cross_validation.group_col` must remain `participant_id`.
Using standard KFold instead of GroupKFold leaks participant identity.

---

## Reproducibility

All experiments are fully deterministic given a fixed seed:

```python
from src.utils import set_global_seed
set_global_seed(42)  # sets Python, NumPy, PyTorch, CUDA seeds
```

- Every script reads all parameters from `configs/config.yaml`
- MLflow experiment tracking is enabled by default (`experiments/mlruns/`)
- Model checkpoints are saved per fold: `models/checkpoints/hybrid_fold{N}_best.pth`

---

## Key Design Decisions

- **GroupKFold, not KFold** — prevents participant identity leakage across splits
- **Both fusion modes** — `concat` and `cross_attention` are implemented; compare via ablation
- **Bootstrap CI** — all reported metrics include 95% confidence intervals (n=1000)
- **Per-generator metrics** — GAN fakes and diffusion fakes evaluated separately
- **Augmentation disclosed** — any augmented samples are flagged in the dataset

---

## Citation

```bibtex
@misc{okumu2026eyetracking,
  author    = {Okumuş, Umutcan},
  title     = {Eye-Tracking Based Deepfake Detection: Analyzing Human Gaze
               Patterns for Facial Authenticity},
  year      = {2026},
  note      = {CMPE 490 Senior Project, TED University},
}
```

---

## Ethics

This study involves human participants. IRB approval from TED University
Ethics Committee is required before any data collection. Do not run the
eye-tracking experiment without documented institutional approval.
