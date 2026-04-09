"""
B22 — Master Figure Generation Script.

Produces all publication-quality figures from saved results in a single run:
  1.  Confusion matrices (per model, per generator)
  2.  ROC curves (all models on one plot)
  3.  Feature importance bar chart (Random Forest)
  4.  Gaze feature distribution violin/box plots (real vs. fake)
  5.  Gaze heatmap comparison (delegates to heatmaps.py)
  6.  t-SNE / UMAP embedding scatter plot (delegates to embeddings.py)
  7.  Training loss/metric curves (from saved history)
  8.  Cross-generator comparison bar chart

All figures: matplotlib rcParams publication style (300 DPI, no serif font
dependency), saved as PNG + PDF.

Run:
    python src/visualization/figures.py --config configs/config.yaml \
        --results-dir results/ \
        --output results/figures/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for script use
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from src.utils import get_logger, load_config, set_global_seed

logger = get_logger(__name__)

LABEL_DISPLAY = {
    "real": "Real",
    "gan_fake": "GAN Fake",
    "diffusion_fake": "Diffusion Fake",
}
MODEL_DISPLAY = {
    "svm": "SVM",
    "rf": "Random Forest",
    "lstm": "BiLSTM",
    "vit_only": "ViT-Only",
    "hybrid": "Hybrid (ours)",
}
MODEL_COLORS = {
    "svm": "#607D8B",
    "rf": "#795548",
    "lstm": "#9C27B0",
    "vit_only": "#2196F3",
    "hybrid": "#F44336",
}


def apply_paper_style(cfg) -> None:
    """Apply publication-quality matplotlib style."""
    plt.rcParams.update({
        "figure.dpi": int(cfg.figures.dpi),
        "font.size": int(cfg.figures.font_size),
        "axes.titlesize": int(cfg.figures.font_size) + 1,
        "axes.labelsize": int(cfg.figures.font_size),
        "xtick.labelsize": int(cfg.figures.font_size) - 1,
        "ytick.labelsize": int(cfg.figures.font_size) - 1,
        "legend.fontsize": int(cfg.figures.font_size) - 1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "savefig.dpi": int(cfg.figures.dpi),
    })


def save_figure(fig: plt.Figure, output_path: Path, dpi: int = 300) -> None:
    """Save figure as PNG and PDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s (+ PDF)", output_path)


# ── 1. Confusion Matrix ───────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path,
    title: str = "Confusion Matrix",
    cmap: str = "Blues",
    dpi: int = 300,
) -> None:
    """Plot and save a confusion matrix.

    Args:
        cm: Confusion matrix array (n_classes, n_classes).
        class_names: List of class label strings.
        output_path: Output file path.
        title: Figure title.
        cmap: Colormap name.
        dpi: Output DPI.
    """
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=True, cmap=cmap, values_format="d")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    save_figure(fig, output_path, dpi)


def plot_all_confusion_matrices(
    results_dir: Path,
    output_dir: Path,
    dpi: int = 300,
) -> None:
    """Load all model result JSONs and plot their confusion matrices.

    Expects JSON files with a 'confusion_matrix' key (list-of-lists).
    """
    result_files = list(results_dir.glob("*results.json"))
    if not result_files:
        logger.warning("No result JSON files found in %s", results_dir)
        return

    for result_file in result_files:
        with open(result_file) as f:
            data = json.load(f)

        cm_data = data.get("confusion_matrix")
        if cm_data is None:
            continue

        model_name = result_file.stem.replace("_results", "")
        cm = np.array(cm_data)
        plot_confusion_matrix(
            cm=cm,
            class_names=["Real", "Fake"],
            output_path=output_dir / f"confusion_matrix_{model_name}.png",
            title=f"Confusion Matrix — {MODEL_DISPLAY.get(model_name, model_name)}",
            dpi=dpi,
        )


# ── 2. ROC Curves ─────────────────────────────────────────────────────────────

def plot_roc_curves(
    roc_data: dict[str, dict],
    output_path: Path,
    dpi: int = 300,
) -> None:
    """Plot ROC curves for multiple models on one axis.

    Args:
        roc_data: Dict of model_name → {'fpr': [...], 'tpr': [...], 'auc': float}.
        output_path: Output file path.
        dpi: Output DPI.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.50)", alpha=0.5)

    for model_name, roc in roc_data.items():
        fpr = np.array(roc["fpr"])
        tpr = np.array(roc["tpr"])
        auc_val = roc.get("auc", 0.0)
        label = f"{MODEL_DISPLAY.get(model_name, model_name)} (AUC={auc_val:.3f})"
        ax.plot(fpr, tpr, lw=2, color=MODEL_COLORS.get(model_name, "gray"), label=label)

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models", fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    save_figure(fig, output_path, dpi)


def load_and_plot_roc_curves(
    results_dir: Path,
    output_dir: Path,
    dpi: int = 300,
) -> None:
    """Load ROC data from result JSONs and plot combined ROC figure."""
    roc_data: dict[str, dict] = {}
    for result_file in results_dir.glob("*results.json"):
        with open(result_file) as f:
            data = json.load(f)
        roc = data.get("roc_curve")
        if roc:
            model_name = result_file.stem.replace("_results", "")
            roc_data[model_name] = roc

    if roc_data:
        plot_roc_curves(roc_data, output_dir / "roc_curves_all_models.png", dpi)


# ── 3. Feature Importance ─────────────────────────────────────────────────────

def plot_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    output_path: Path,
    top_n: int = 20,
    title: str = "Random Forest Feature Importance",
    dpi: int = 300,
) -> None:
    """Horizontal bar chart of top-N feature importances.

    Args:
        feature_names: Feature name strings.
        importances: Importance scores.
        output_path: Output file path.
        top_n: Number of top features to display.
        title: Figure title.
        dpi: Output DPI.
    """
    idx = np.argsort(importances)[::-1][:top_n]
    top_names = [feature_names[i] for i in idx]
    top_vals = importances[idx]

    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.35)))
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, top_n))[::-1]
    bars = ax.barh(range(top_n), top_vals[::-1], color=colors[::-1], edgecolor="none")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([n.replace("aoi_trans_", "trans.").replace("aoi_count_", "cnt.") for n in top_names[::-1]])
    ax.set_xlabel("Feature Importance (Gini)")
    ax.set_title(title, fontweight="bold")
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
    plt.tight_layout()
    save_figure(fig, output_path, dpi)


def load_and_plot_feature_importance(
    results_dir: Path,
    output_dir: Path,
    dpi: int = 300,
) -> None:
    """Load RF results JSON and plot feature importance."""
    rf_result_path = results_dir / "rf_results.json"
    if not rf_result_path.exists():
        logger.warning("RF results not found: %s", rf_result_path)
        return

    with open(rf_result_path) as f:
        data = json.load(f)

    fi = data.get("feature_importance", [])
    if not fi:
        return

    names = [r["feature"] for r in fi]
    vals = np.array([r["importance"] for r in fi])
    plot_feature_importance(
        names, vals, output_dir / "feature_importance_rf.png", top_n=20, dpi=dpi
    )


# ── 4. Feature Distribution Violin Plots ────────────────────────────────────

def plot_feature_distributions(
    features_df: pd.DataFrame,
    feature_names: Optional[list[str]] = None,
    output_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    n_cols: int = 4,
    dpi: int = 300,
) -> None:
    """Violin plots comparing feature distributions across real/fake labels.

    Args:
        features_df: Feature DataFrame with 'label' column.
        feature_names: Features to plot (defaults to top scalar features).
        output_path: Single combined figure path.
        output_dir: Directory to save per-feature plots.
        n_cols: Number of columns in combined figure.
        dpi: Output DPI.
    """
    non_feat = {"participant_id", "image_id", "label", "augmented", "algorithm"}
    scalar_feats = [
        c for c in features_df.select_dtypes(include=[np.number]).columns
        if c not in non_feat and not c.startswith("aoi_trans_")
    ]

    if feature_names is None:
        # Plot the most interpretable scalar features
        priority = [
            "fixation_count", "mean_fixation_duration", "total_fixation_duration",
            "saccade_count", "mean_saccade_amplitude", "gaze_entropy",
            "convex_hull_area", "scanpath_length",
        ]
        feature_names = [f for f in priority if f in scalar_feats] + [
            f for f in scalar_feats if f not in priority
        ]
        feature_names = feature_names[:16]  # cap at 16 for readability

    labels_present = sorted(features_df["label"].unique())
    label_colors = {
        "real": "#2196F3",
        "gan_fake": "#F44336",
        "diffusion_fake": "#FF9800",
    }

    n_feats = len(feature_names)
    n_rows = (n_feats + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3.5))
    axes = axes.flatten() if n_feats > 1 else [axes]

    for ax_idx, feat in enumerate(feature_names):
        ax = axes[ax_idx]
        data_per_label = [features_df[features_df["label"] == lbl][feat].dropna().values for lbl in labels_present]
        colors = [label_colors.get(lbl, "gray") for lbl in labels_present]
        display_labels = [LABEL_DISPLAY.get(lbl, lbl) for lbl in labels_present]

        parts = ax.violinplot(data_per_label, positions=range(len(labels_present)), showmedians=True, showextrema=True)
        for i, (pc, color) in enumerate(zip(parts["bodies"], colors)):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
        for element in ["cmedians", "cbars", "cmins", "cmaxes"]:
            if element in parts:
                parts[element].set_color("black")
                parts[element].set_linewidth(1.0)

        ax.set_xticks(range(len(labels_present)))
        ax.set_xticklabels(display_labels, rotation=15, ha="right", fontsize=8)
        ax.set_title(feat.replace("_", " ").title(), fontsize=9, pad=4)
        ax.grid(True, alpha=0.3, axis="y")

    # Hide unused axes
    for ax in axes[n_feats:]:
        ax.set_visible(False)

    fig.suptitle("Gaze Feature Distributions: Real vs. Fake", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    if output_path:
        save_figure(fig, output_path, dpi)
    elif output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_figure(fig, output_dir / "feature_distributions.png", dpi)
    else:
        plt.show()


# ── 5. Cross-Generator Comparison Bar Chart ───────────────────────────────────

def plot_cross_generator_comparison(
    cross_gen_df: pd.DataFrame,
    output_path: Path,
    metric: str = "auc_roc",
    dpi: int = 300,
) -> None:
    """Bar chart comparing models across cross-generator protocols.

    Args:
        cross_gen_df: Summary DataFrame from cross_generator_results.csv.
        output_path: Output file path.
        metric: Metric column to plot ('auc_roc', 'f1_binary', 'accuracy').
        dpi: Output DPI.
    """
    protocols = cross_gen_df["protocol"].unique()
    models = cross_gen_df["model"].unique()
    x = np.arange(len(protocols))
    width = 0.8 / max(len(models), 1)

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, model in enumerate(models):
        subset = cross_gen_df[cross_gen_df["model"] == model]
        values = [subset[subset["protocol"] == p][metric].values[0] if len(subset[subset["protocol"] == p]) > 0 else 0 for p in protocols]
        ci_lower = [subset[subset["protocol"] == p]["auc_ci_lower"].values[0] if "auc_ci_lower" in subset.columns and metric == "auc_roc" and len(subset[subset["protocol"] == p]) > 0 else 0 for p in protocols]
        ci_upper = [subset[subset["protocol"] == p]["auc_ci_upper"].values[0] if "auc_ci_upper" in subset.columns and metric == "auc_roc" and len(subset[subset["protocol"] == p]) > 0 else 0 for p in protocols]
        yerr = [np.array(values) - np.array(ci_lower), np.array(ci_upper) - np.array(values)] if metric == "auc_roc" else None

        ax.bar(
            x + i * width - 0.4 + width / 2,
            values,
            width=width * 0.9,
            label=MODEL_DISPLAY.get(model, model),
            color=MODEL_COLORS.get(model, f"C{i}"),
            yerr=yerr,
            capsize=3,
            error_kw={"elinewidth": 1},
        )

    ax.set_xticks(x)
    protocol_labels = [p.replace("_to_", " → ").replace("_", " ").title() for p in protocols]
    ax.set_xticklabels(protocol_labels, fontsize=10)
    ax.set_ylabel(metric.replace("_", " ").upper())
    ax.set_title("Cross-Generator Generalization", fontweight="bold")
    ax.legend(framealpha=0.9)
    ax.set_ylim([0, 1.05])
    ax.axhline(0.5, color="gray", linestyle="--", lw=1, alpha=0.6, label="Chance")
    save_figure(fig, output_path, dpi)


# ── 6. Performance Comparison Table Figure ────────────────────────────────────

def plot_performance_table(
    results: dict[str, dict],
    output_path: Path,
    metrics: list[str] = ("accuracy_mean", "auc_roc_mean", "f1_mean"),
    dpi: int = 300,
) -> None:
    """Bar chart comparing all models on key metrics.

    Args:
        results: Dict of model_name → results dict with mean metric values.
        output_path: Output file path.
        metrics: Metric keys to include.
        dpi: Output DPI.
    """
    models = list(results.keys())
    n_metrics = len(metrics)
    x = np.arange(len(models))
    width = 0.8 / n_metrics

    metric_labels = {
        "accuracy_mean": "Accuracy",
        "auc_roc_mean": "AUC-ROC",
        "f1_mean": "F1",
        "f1_binary_mean": "F1 (binary)",
    }
    metric_colors = ["#2196F3", "#4CAF50", "#FF9800"]

    fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.5), 5))

    for m_idx, metric in enumerate(metrics):
        values = [results[model].get(metric, 0) for model in models]
        stds = [results[model].get(metric.replace("_mean", "_std"), 0) for model in models]
        offset = (m_idx - n_metrics / 2 + 0.5) * width

        ax.bar(
            x + offset, values, width=width * 0.9,
            label=metric_labels.get(metric, metric),
            color=metric_colors[m_idx % len(metric_colors)],
            yerr=stds, capsize=3,
            error_kw={"elinewidth": 1},
        )

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_DISPLAY.get(m, m) for m in models], fontsize=10)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison (GroupKFold CV)", fontweight="bold")
    ax.legend()
    ax.set_ylim([0, 1.1])
    ax.axhline(0.5, color="gray", linestyle="--", lw=1, alpha=0.5)
    save_figure(fig, output_path, dpi)


# ── Master Run ────────────────────────────────────────────────────────────────

def generate_all_figures(
    cfg,
    results_dir: Path,
    output_dir: Path,
    features_csv: Optional[Path] = None,
    heatmap_args: Optional[dict] = None,
    embedding_args: Optional[dict] = None,
) -> None:
    """Generate all paper figures from saved result files.

    Args:
        cfg: Config DotDict.
        results_dir: Directory containing JSON result files.
        output_dir: Root output directory for figures.
        features_csv: Path to gaze features CSV (for distribution plots).
        heatmap_args: Optional kwargs for heatmap pipeline.
        embedding_args: Optional kwargs for embedding pipeline.
    """
    apply_paper_style(cfg)
    dpi = int(cfg.figures.dpi)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Confusion matrices
    logger.info("Generating confusion matrices...")
    plot_all_confusion_matrices(results_dir, output_dir / "confusion_matrices", dpi)

    # 2. ROC curves
    logger.info("Generating ROC curves...")
    load_and_plot_roc_curves(results_dir, output_dir, dpi)

    # 3. Feature importance
    logger.info("Generating feature importance chart...")
    baselines_dir = results_dir.parent / "models" / "baselines" if (results_dir.parent / "models").exists() else results_dir
    load_and_plot_feature_importance(baselines_dir, output_dir, dpi)

    # 4. Feature distributions
    if features_csv and features_csv.exists():
        logger.info("Generating feature distribution plots...")
        features_df = pd.read_csv(features_csv)
        if "label" in features_df.columns:
            plot_feature_distributions(features_df, output_dir=output_dir, dpi=dpi)

    # 5. Cross-generator comparison
    cross_gen_csv = results_dir / "cross_generator" / "cross_generator_summary.csv"
    if cross_gen_csv.exists():
        logger.info("Generating cross-generator comparison chart...")
        cross_df = pd.read_csv(cross_gen_csv)
        if "auc_roc" in cross_df.columns:
            plot_cross_generator_comparison(
                cross_df, output_dir / "cross_generator_comparison.png", dpi=dpi
            )

    # 6. Heatmaps (delegate to heatmaps.py)
    if heatmap_args:
        logger.info("Generating heatmaps...")
        from src.visualization.heatmaps import run_heatmap_pipeline
        run_heatmap_pipeline(**heatmap_args)

    # 7. Embeddings (delegate to embeddings.py)
    if embedding_args:
        logger.info("Generating embedding plots...")
        from src.visualization.embeddings import run_embedding_pipeline
        run_embedding_pipeline(**embedding_args)

    # 8. Aggregate model comparison
    all_results: dict[str, dict] = {}
    for result_file in results_dir.glob("*results.json"):
        model_name = result_file.stem.replace("_results", "")
        with open(result_file) as f:
            data = json.load(f)
        if "accuracy_mean" in data:
            all_results[model_name] = data

    if all_results:
        logger.info("Generating model performance comparison chart...")
        plot_performance_table(
            all_results,
            output_dir / "model_performance_comparison.png",
            dpi=dpi,
        )

    logger.info("All figures generated. Output: %s", output_dir)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all paper figures")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--results-dir", default="results/", help="Directory with JSON result files")
    parser.add_argument("--output", default="results/figures/")
    parser.add_argument("--features", default=None, help="Gaze features CSV (for distribution plots)")
    parser.add_argument("--labels", default=None, help="Image labels CSV")
    parser.add_argument("--fixations", default=None, help="Fixations CSV (for heatmaps)")
    parser.add_argument("--image-dir", default=None, help="Stimulus image directory")
    parser.add_argument("--checkpoint", default=None, help="Hybrid model checkpoint for embeddings")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(int(cfg.project.seed))

    heatmap_args = None
    if args.fixations and args.labels and args.image_dir:
        import pandas as pd
        heatmap_args = {
            "fixations_df": pd.read_csv(args.fixations),
            "labels_df": pd.read_csv(args.labels),
            "image_dir": Path(args.image_dir),
            "output_dir": Path(args.output) / "heatmaps",
            "screen_w": int(cfg.gaze.screen_width_px),
            "screen_h": int(cfg.gaze.screen_height_px),
            "dpi": int(cfg.figures.dpi),
        }

    embedding_args = None
    if args.features and args.labels and args.image_dir:
        import pandas as pd
        embedding_args = {
            "features_df": pd.read_csv(args.features),
            "labels_df": pd.read_csv(args.labels),
            "image_dir": Path(args.image_dir),
            "checkpoint_path": Path(args.checkpoint) if args.checkpoint else None,
            "cfg": cfg,
            "output_dir": Path(args.output) / "embeddings",
            "method": "both",
            "seed": int(cfg.project.seed),
            "dpi": int(cfg.figures.dpi),
        }

    generate_all_figures(
        cfg=cfg,
        results_dir=Path(args.results_dir),
        output_dir=Path(args.output),
        features_csv=Path(args.features) if args.features else None,
        heatmap_args=heatmap_args,
        embedding_args=embedding_args,
    )


if __name__ == "__main__":
    main()
