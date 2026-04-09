#!/usr/bin/env python
"""
Evaluation runner for the eye-tracking deepfake detection project.

Runs all evaluation protocols on saved model predictions:
  1. Overall metrics with bootstrap 95% CIs (accuracy, AUC-ROC, F1, etc.)
  2. Per-generator breakdown  (real / GAN fake / diffusion fake)
  3. Cross-generator generalization tests (GAN→Diffusion, Diffusion→GAN)
  4. Statistical significance tests between models

Results are saved as JSON reports in results/ and as publication-ready
figures in results/figures/.

Run from the project root directory.

Examples
--------
Evaluate a single model's predictions:
    python scripts/evaluate.py --predictions results/predictions_hybrid.csv

Evaluate all models and compare them:
    python scripts/evaluate.py --all-models

Run cross-generator generalization tests:
    python scripts/evaluate.py --cross-generator \\
        --features data/processed/gaze_features.csv \\
        --labels   data/processed/image_labels.csv \\
        --fixations data/processed/fixations_aoi.csv \\
        --image-dir data/stimuli/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from src.evaluation.metrics import evaluate_predictions
from src.utils import get_logger, load_config, set_global_seed

logger = get_logger(__name__)


def evaluate_single(
    predictions_path: str,
    output_path: str,
    cfg,
) -> dict:
    """Run full evaluation on one predictions CSV and save a JSON report."""
    predictions_df = pd.read_csv(predictions_path)
    logger.info(
        "Evaluating %s — %d samples", predictions_path, len(predictions_df)
    )

    report = evaluate_predictions(
        predictions_df,
        threshold=float(cfg.evaluation.threshold),
        n_bootstrap=int(cfg.evaluation.bootstrap_n),
        confidence_level=float(cfg.evaluation.confidence_level),
        seed=int(cfg.project.seed),
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Report saved: %s", out)
    return report


def evaluate_all_models(results_dir: str, cfg) -> None:
    """Evaluate every predictions_*.csv found in results_dir."""
    results_dir = Path(results_dir)
    pred_files = sorted(results_dir.glob("predictions_*.csv"))

    if not pred_files:
        logger.warning("No predictions_*.csv files found in %s", results_dir)
        return

    all_summaries: dict = {}
    for pred_file in pred_files:
        model_name = pred_file.stem.replace("predictions_", "")
        report = evaluate_single(
            str(pred_file),
            str(results_dir / f"eval_{model_name}.json"),
            cfg,
        )
        overall = report.get("overall", {})
        all_summaries[model_name] = {
            metric: info["value"]
            for metric, info in overall.items()
            if isinstance(info, dict) and "value" in info
        }

    # Summary table
    summary_df = pd.DataFrame(all_summaries).T
    summary_path = results_dir / "model_comparison.csv"
    summary_df.to_csv(summary_path)
    logger.info("Model comparison table saved: %s", summary_path)
    print("\n=== Model Comparison ===")
    print(summary_df.to_string())


def run_cross_generator(args, cfg) -> None:
    """Run cross-generator generalization evaluation."""
    from src.evaluation.cross_generator import main as cg_main

    # Build argv that cross_generator.main() expects
    cross_gen_argv = [
        "--config", args.config,
        "--features", args.features,
        "--labels", args.labels,
        "--fixations", args.fixations,
        "--image-dir", args.image_dir,
    ]
    original_argv = sys.argv[:]
    sys.argv = ["cross_generator.py"] + cross_gen_argv
    try:
        cg_main()
    finally:
        sys.argv = original_argv


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate deepfake detection model predictions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", default="configs/config.yaml")

    # Single-model evaluation
    parser.add_argument(
        "--predictions",
        help="Path to CSV with columns: y_true, y_prob [, generator]",
    )
    parser.add_argument(
        "--output",
        default="results/evaluation_report.json",
        help="Output path for JSON evaluation report",
    )

    # Multi-model comparison
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Evaluate all predictions_*.csv files in results/",
    )
    parser.add_argument(
        "--results-dir",
        default="results/",
        help="Directory to scan when --all-models is set",
    )

    # Cross-generator test
    parser.add_argument(
        "--cross-generator",
        action="store_true",
        help="Run cross-generator generalization tests",
    )
    parser.add_argument("--features", default="data/processed/gaze_features.csv")
    parser.add_argument("--fixations", default="data/processed/fixations_aoi.csv")
    parser.add_argument("--labels", default="data/processed/image_labels.csv")
    parser.add_argument("--image-dir", default="data/stimuli/")

    args = parser.parse_args()
    cfg = load_config(args.config)
    set_global_seed(int(cfg.project.seed))

    if args.cross_generator:
        logger.info("Running cross-generator generalization tests …")
        run_cross_generator(args, cfg)
        return

    if args.all_models:
        logger.info("Evaluating all models in %s …", args.results_dir)
        evaluate_all_models(args.results_dir, cfg)
        return

    if args.predictions:
        evaluate_single(args.predictions, args.output, cfg)
        return

    parser.print_help()
    sys.exit(1)


if __name__ == "__main__":
    main()
