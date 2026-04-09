#!/usr/bin/env python
"""
Train any model variant for the eye-tracking deepfake detection project.

Wraps src/models/train.py — all hyperparameters live in configs/config.yaml.
Run from the project root directory.

Examples
--------
Train the main hybrid model:
    python scripts/train_model.py --model hybrid

Train all baselines + hybrid in sequence:
    python scripts/train_model.py --model all

Train LSTM with a custom config:
    python scripts/train_model.py --model lstm --config configs/config.yaml

Model choices
-------------
  hybrid   Gaze-feature MLP + ViT cross-attention fusion  (main contribution)
  lstm     BiLSTM scanpath baseline
  vit      ViT-only (FA-ViT) baseline
  svm      SVM on gaze feature vector
  rf       Random Forest on gaze feature vector
  all      Train all five in order: svm → rf → lstm → vit → hybrid
"""

import sys
from pathlib import Path

# Allow running from any working directory.
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.train import main

if __name__ == "__main__":
    main()
