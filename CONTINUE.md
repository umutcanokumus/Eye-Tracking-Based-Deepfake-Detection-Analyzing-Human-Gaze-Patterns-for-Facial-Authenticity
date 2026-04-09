cat > CONTINUE.md << 'EOF'
# PROJECT CONTEXT — READ THIS FIRST

## Project
Eye-Tracking Based Deepfake Detection — TED University CMPE 490
Hybrid ML model: Human gaze features + ViT image embeddings → Real/Fake classifier

## How to Continue
1. Check which files exist in src/, tests/, scripts/, configs/
2. Cross-reference against the 23 steps below
3. Continue from the first incomplete or missing step
4. Do not rewrite already working code

## 23 Development Steps Status (update as you go)
- B1:  Project structure & reproducibility
- B2:  Data download & validation pipeline
- B3:  StyleGAN3 image generation script
- B4:  Fixation extraction (IVT + I-DT algorithms)
- B5:  AOI-based fixation labeling (MediaPipe)
- B6:  Gaze feature extraction module
- B7:  Calibration quality filter
- B8:  Gaze data augmentation
- B9:  Baseline 1 — Classical ML (SVM + Random Forest)
- B10: Baseline 2 — LSTM scanpath classifier
- B11: Baseline 3 — ViT-only classifier
- B12: Main model — Hybrid fusion architecture
- B13: Loss function & training strategy
- B14: GroupKFold cross-validation (group=participant_id)
- B15: Metrics computation module
- B16: Cross-generator generalization test
- B17: Heatmap generation pipeline
- B18: t-SNE / UMAP visualization
- B19: Statistical significance tests
- B20: Experiment management (MLflow/WandB)
- B21: Automated test suite (pytest)
- B22: Figure generation script
- B23: Reproducibility package & README

## Critical Rules (never forget)
- GroupKFold by participant_id — same participant NEVER in train and test
- No hardcoded paths — everything through config.yaml
- All random seeds fixed and logged
- Every module must have docstrings and type hints
EOF