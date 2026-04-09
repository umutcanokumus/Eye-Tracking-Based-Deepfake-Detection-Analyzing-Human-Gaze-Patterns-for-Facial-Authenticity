"""
B20 — Experiment Tracking Module.

Central location for all MLflow / WandB experiment logging.
Import ExperimentTracker from here instead of using the loggers inline.

Usage:
    from src.tracking import ExperimentTracker

    tracker = ExperimentTracker(cfg, run_name="hybrid_concat_001")
    tracker.log_params({"lr": 1e-4, "batch_size": 32})
    tracker.log_metrics({"val_auc": 0.87}, step=10)
    tracker.log_artifact("results/predictions.csv")
    tracker.finish()
"""

from src.tracking.experiment_tracker import ExperimentTracker

__all__ = ["ExperimentTracker"]
