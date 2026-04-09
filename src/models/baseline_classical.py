"""
B9 — Baseline 1: Classical ML Pipeline (SVM + Random Forest).

Pipeline: StandardScaler → PCA (optional) → SVM (RBF) / Random Forest
GroupKFold cross-validation — group=participant_id to prevent data leakage.

Run:
    python src/models/baseline_classical.py --config configs/config.yaml \
        --features data/processed/gaze_features.csv
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.utils import get_logger, load_config, set_global_seed

logger = get_logger(__name__)

# Feature columns (exclude metadata)
NON_FEATURE_COLS = {"participant_id", "image_id", "label", "augmented", "algorithm"}


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return numeric feature column names (excluding metadata)."""
    return [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in NON_FEATURE_COLS
    ]


def build_svm_pipeline(use_pca: bool = False, pca_variance: float = 0.95) -> Pipeline:
    """Build SVM classification pipeline.

    Args:
        use_pca: Whether to include PCA dimensionality reduction.
        pca_variance: Explained variance ratio for PCA.

    Returns:
        scikit-learn Pipeline.
    """
    steps = [("scaler", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(n_components=pca_variance, random_state=42)))
    steps.append(("clf", SVC(kernel="rbf", probability=True, random_state=42)))
    return Pipeline(steps)


def build_rf_pipeline(use_pca: bool = False, pca_variance: float = 0.95) -> Pipeline:
    """Build Random Forest classification pipeline.

    Args:
        use_pca: Whether to include PCA dimensionality reduction.
        pca_variance: Explained variance ratio for PCA.

    Returns:
        scikit-learn Pipeline.
    """
    steps = [("scaler", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(n_components=pca_variance, random_state=42)))
    steps.append(("clf", RandomForestClassifier(n_jobs=-1, random_state=42)))
    return Pipeline(steps)


def get_svm_param_grid() -> dict:
    return {
        "clf__C": [0.1, 1, 10, 100],
        "clf__gamma": ["scale", "auto", 0.001, 0.01],
    }


def get_rf_param_grid() -> dict:
    return {
        "clf__n_estimators": [100, 200, 500],
        "clf__max_depth": [None, 5, 10, 20],
        "clf__min_samples_split": [2, 5],
    }


def train_classical_model(
    features_df: pd.DataFrame,
    model_type: str = "svm",
    n_splits: int = 5,
    use_pca: bool = False,
    pca_variance: float = 0.95,
    output_dir: Path = Path("models/baselines"),
) -> dict:
    """Train and evaluate a classical ML model with GroupKFold cross-validation.

    CRITICAL: Uses GroupKFold with group=participant_id so the same participant
    never appears in both train and test — prevents identity-based data leakage.

    Args:
        features_df: Feature DataFrame with 'participant_id', 'image_id', 'label'.
        model_type: 'svm' or 'rf'.
        n_splits: Number of GroupKFold folds.
        use_pca: Whether to use PCA.
        pca_variance: PCA explained variance threshold.
        output_dir: Directory to save model and results.

    Returns:
        Dict with cross-validation results and feature importances.
    """
    feature_cols = get_feature_cols(features_df)
    X = features_df[feature_cols].values
    y = (features_df["label"] != "real").astype(int).values  # 0=real, 1=fake
    groups = features_df["participant_id"].values

    logger.info(
        "Training %s | %d samples, %d features, %d participants",
        model_type.upper(), len(X), len(feature_cols), len(np.unique(groups)),
    )

    # Build pipeline
    if model_type == "svm":
        pipeline = build_svm_pipeline(use_pca, pca_variance)
        param_grid = get_svm_param_grid()
    elif model_type == "rf":
        pipeline = build_rf_pipeline(use_pca, pca_variance)
        param_grid = get_rf_param_grid()
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # CRITICAL: GroupKFold — same participant NEVER in train and test
    gkf = GroupKFold(n_splits=n_splits)

    # Inner CV for hyperparameter tuning (also group-aware)
    # We use a simplified inner CV here (first fold's train set) for speed
    # For publication, replace with nested GroupKFold
    inner_cv = GroupKFold(n_splits=3)
    grid_search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=inner_cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
        verbose=0,
    )

    # Outer CV for performance estimation
    from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

    fold_results: list[dict] = []
    all_y_true: list[int] = []
    all_y_pred: list[int] = []
    all_y_prob: list[float] = []

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        g_train = groups[train_idx]

        # Fit with inner CV on training fold
        grid_search.fit(X_train, y_train, groups=g_train)
        best_model = grid_search.best_estimator_

        y_prob = best_model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        fold_acc = accuracy_score(y_test, y_pred)
        fold_auc = roc_auc_score(y_test, y_prob)
        fold_f1 = f1_score(y_test, y_pred, zero_division=0)

        fold_results.append({
            "fold": fold_idx,
            "accuracy": fold_acc,
            "auc_roc": fold_auc,
            "f1": fold_f1,
            "best_params": grid_search.best_params_,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
        })
        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())
        all_y_prob.extend(y_prob.tolist())

        logger.info(
            "Fold %d: acc=%.4f, auc=%.4f, f1=%.4f | best=%s",
            fold_idx, fold_acc, fold_auc, fold_f1, grid_search.best_params_,
        )

    # Aggregate results
    accs = [r["accuracy"] for r in fold_results]
    aucs = [r["auc_roc"] for r in fold_results]
    f1s = [r["f1"] for r in fold_results]

    aggregate = {
        "model": model_type,
        "n_splits": n_splits,
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "auc_roc_mean": float(np.mean(aucs)),
        "auc_roc_std": float(np.std(aucs)),
        "f1_mean": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s)),
        "fold_results": fold_results,
        "feature_cols": feature_cols,
    }

    logger.info(
        "%s results: AUC=%.4f±%.4f, F1=%.4f±%.4f",
        model_type.upper(),
        aggregate["auc_roc_mean"], aggregate["auc_roc_std"],
        aggregate["f1_mean"], aggregate["f1_std"],
    )

    # Feature importance (Random Forest only)
    if model_type == "rf":
        # Fit final model on all data
        grid_search.fit(X, y, groups=groups)
        best_rf = grid_search.best_estimator_.named_steps["clf"]
        importances = best_rf.feature_importances_
        fi_df = pd.DataFrame(
            {"feature": feature_cols, "importance": importances}
        ).sort_values("importance", ascending=False)
        aggregate["feature_importance"] = fi_df.to_dict("records")
        logger.info("Top-5 features:\n%s", fi_df.head(5).to_string())

    # Save outputs
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / f"{model_type}_results.json"
    with open(result_path, "w") as f:
        json.dump(aggregate, f, indent=2)

    # Save best model (retrained on full data)
    grid_search.fit(X, y, groups=groups)
    model_path = output_dir / f"{model_type}_best_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(grid_search.best_estimator_, f)
    logger.info("Model saved: %s", model_path)

    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train classical ML baseline")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--features", required=True, help="Gaze features CSV path")
    parser.add_argument("--model", choices=["svm", "rf", "both"], default="both")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.project.seed)

    features_df = pd.read_csv(args.features)
    m = cfg.model
    cv = cfg.cross_validation
    out_dir = Path(cfg.paths.baselines)

    if args.model in ("svm", "both"):
        train_classical_model(
            features_df, model_type="svm",
            n_splits=int(cv.n_splits),
            use_pca=bool(m.use_pca),
            pca_variance=float(m.pca_variance_ratio),
            output_dir=out_dir,
        )

    if args.model in ("rf", "both"):
        train_classical_model(
            features_df, model_type="rf",
            n_splits=int(cv.n_splits),
            use_pca=bool(m.use_pca),
            pca_variance=float(m.pca_variance_ratio),
            output_dir=out_dir,
        )


if __name__ == "__main__":
    main()
