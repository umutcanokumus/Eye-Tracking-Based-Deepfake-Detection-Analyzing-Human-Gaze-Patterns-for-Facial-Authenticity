#!/usr/bin/env python
"""
End-to-end pipeline runner for eye-tracking deepfake detection.

Executes all pipeline stages in order.  Each stage can be skipped with
--skip-<stage> if you already have its outputs, making re-runs fast.

Pipeline stages
---------------
  1. validate    Validate raw data files (data/raw/)
  2. features    Extract fixations, label AOIs, compute gaze feature vector
  3. train       Train all models (svm, rf, lstm, vit, hybrid)
  4. evaluate    Run evaluation + cross-generator generalization tests
  5. figures     Generate all publication figures

Usage
-----
Run the full pipeline from scratch:
    python scripts/run_pipeline.py

Skip data validation (raw data already verified):
    python scripts/run_pipeline.py --skip-validate

Re-run only training + evaluation:
    python scripts/run_pipeline.py --skip-validate --skip-features

Run a single stage:
    python scripts/run_pipeline.py --only-stage features

All settings live in configs/config.yaml — no hardcoded values here.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import get_logger, load_config, set_global_seed, ensure_dirs

logger = get_logger(__name__)

STAGES = ["validate", "features", "train", "evaluate", "figures"]


# ── Stage implementations ─────────────────────────────────────────────────────

def stage_validate(cfg, args) -> None:
    """Stage 1: Validate raw gaze data and stimulus images."""
    logger.info("[1/5] Validating raw data …")
    from src.data.validate import validate_dataset
    report = validate_dataset(
        data_root=Path(cfg.paths.raw),
        stimuli_root=Path(cfg.paths.stimuli),
    )
    out = Path(cfg.paths.results) / "validation_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Validation report saved: %s", out)


def stage_features(cfg, args) -> None:
    """Stage 2: Fixation extraction → AOI labeling → gaze feature vector."""
    processed = Path(cfg.paths.processed)
    processed.mkdir(parents=True, exist_ok=True)

    # 2a: Fixation extraction
    logger.info("[2/5] Extracting fixations …")
    from src.features.fixation_extraction import extract_fixations_from_directory
    fixations_df = extract_fixations_from_directory(
        data_dir=Path(cfg.paths.raw),
        algorithm=str(cfg.gaze.fixation_algorithm),
        sampling_rate=float(cfg.gaze.ivt_sampling_rate),
        velocity_threshold=float(cfg.gaze.ivt_velocity_threshold),
        min_duration_ms=float(cfg.gaze.ivt_min_fixation_duration),
    )
    fixations_path = processed / "fixations.csv"
    fixations_df.to_csv(fixations_path, index=False)
    logger.info("Fixations saved: %s (%d rows)", fixations_path, len(fixations_df))

    # 2b: AOI labeling
    logger.info("[2/5] Labeling AOIs …")
    from src.features.aoi_labeling import label_fixations_with_aoi
    fixations_aoi_df = label_fixations_with_aoi(
        fixations_df=fixations_df,
        stimuli_dir=Path(cfg.paths.stimuli),
        detector=str(cfg.aoi.detector),
    )
    aoi_path = processed / "fixations_aoi.csv"
    fixations_aoi_df.to_csv(aoi_path, index=False)
    logger.info("AOI-labeled fixations saved: %s", aoi_path)

    # 2c: Gaze feature extraction
    logger.info("[2/5] Computing gaze features …")
    from src.features.gaze_features import compute_all_features
    features_df = compute_all_features(
        fixations_aoi_df=fixations_aoi_df,
        grid_size=int(cfg.gaze.grid_size),
        screen_width_px=int(cfg.gaze.screen_width_px),
        screen_height_px=int(cfg.gaze.screen_height_px),
    )
    features_path = processed / "gaze_features.csv"
    features_df.to_csv(features_path, index=False)
    logger.info(
        "Gaze features saved: %s (%d samples × %d features)",
        features_path, len(features_df), features_df.shape[1],
    )


def stage_train(cfg, args) -> None:
    """Stage 3: Train all model variants."""
    logger.info("[3/5] Training models …")
    processed = Path(cfg.paths.processed)

    from src.models.train import train_model

    # Build a minimal args-like object with data paths
    class _DataArgs:
        features = str(processed / "gaze_features.csv")
        fixations = str(processed / "fixations_aoi.csv")
        labels = str(processed / "image_labels.csv")
        image_dir = str(cfg.paths.stimuli)

    data_args = _DataArgs()

    models_to_train = args.models.split(",") if args.models else [
        "svm", "rf", "lstm", "vit", "hybrid"
    ]

    all_results: dict = {}
    for model_type in models_to_train:
        logger.info("Training %s …", model_type.upper())
        results = train_model(model_type, cfg, data_args)
        all_results[model_type] = results

    out_path = Path(cfg.paths.results) / "all_model_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("All training results saved: %s", out_path)


def stage_evaluate(cfg, args) -> None:
    """Stage 4: Full evaluation including cross-generator tests."""
    logger.info("[4/5] Running evaluation …")
    results_dir = Path(cfg.paths.results)

    # Overall + per-model evaluation
    pred_files = sorted(results_dir.glob("predictions_*.csv"))
    if pred_files:
        import pandas as pd
        from src.evaluation.metrics import evaluate_predictions

        summaries: dict = {}
        for pred_file in pred_files:
            model_name = pred_file.stem.replace("predictions_", "")
            predictions_df = pd.read_csv(pred_file)
            report = evaluate_predictions(
                predictions_df,
                threshold=float(cfg.evaluation.threshold),
                n_bootstrap=int(cfg.evaluation.bootstrap_n),
                confidence_level=float(cfg.evaluation.confidence_level),
                seed=int(cfg.project.seed),
            )
            report_path = results_dir / f"eval_{model_name}.json"
            with open(report_path, "w") as f:
                json.dump(report, f, indent=2)
            overall = report.get("overall", {})
            summaries[model_name] = {
                m: info["value"]
                for m, info in overall.items()
                if isinstance(info, dict) and "value" in info
            }

        summary_df = pd.DataFrame(summaries).T
        summary_path = results_dir / "model_comparison.csv"
        summary_df.to_csv(summary_path)
        logger.info("Model comparison table: %s", summary_path)
        print("\n=== Final Model Comparison ===")
        print(summary_df.to_string())
    else:
        logger.warning(
            "No predictions_*.csv found in %s — run training first", results_dir
        )


def stage_figures(cfg, args) -> None:
    """Stage 5: Generate publication-ready figures."""
    logger.info("[5/5] Generating figures …")
    results_dir = Path(cfg.paths.results)
    figures_dir = Path(cfg.paths.figures)
    figures_dir.mkdir(parents=True, exist_ok=True)

    from src.visualization.figures import generate_all_figures
    generate_all_figures(
        results_dir=results_dir,
        figures_dir=figures_dir,
        cfg=cfg,
    )
    logger.info("Figures saved to %s", figures_dir)


# ── Main ─────────────────────────────────────────────────────────────────────

_STAGE_FN = {
    "validate": stage_validate,
    "features": stage_features,
    "train": stage_train,
    "evaluate": stage_evaluate,
    "figures": stage_figures,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end pipeline for eye-tracking deepfake detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--only-stage",
        choices=STAGES,
        help="Run only this single stage (skips all others)",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated list of models to train (default: all five). "
             "E.g. --models hybrid,lstm",
    )

    for stage in STAGES:
        parser.add_argument(
            f"--skip-{stage}",
            action="store_true",
            help=f"Skip the {stage} stage",
        )

    args = parser.parse_args()
    cfg = load_config(args.config)
    set_global_seed(int(cfg.project.seed))
    ensure_dirs(cfg)

    stages_to_run = (
        [args.only_stage] if args.only_stage
        else [s for s in STAGES if not getattr(args, f"skip_{s}", False)]
    )

    logger.info(
        "Pipeline starting — stages: %s | seed=%s",
        ", ".join(stages_to_run),
        cfg.project.seed,
    )
    t0 = time.time()

    for stage in stages_to_run:
        t_stage = time.time()
        try:
            _STAGE_FN[stage](cfg, args)
        except Exception as exc:
            logger.error("Stage '%s' failed: %s", stage, exc, exc_info=True)
            sys.exit(1)
        logger.info(
            "Stage '%s' done in %.1f s", stage, time.time() - t_stage
        )

    logger.info(
        "Pipeline complete in %.1f s", time.time() - t0
    )


if __name__ == "__main__":
    main()
