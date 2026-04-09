"""
B20 — Unified Experiment Tracker (MLflow + WandB).

Replaces the inline ExperimentLogger in src/models/train.py with a proper,
importable module. Both backends are optional — falls back silently if a
library is not installed or its section is disabled in config.yaml.

Each run is identified by:
  run_name : human-readable label  (e.g. "hybrid_concat_1714812345")
  run_id   : UUID assigned by MLflow / WandB (available after init)

Typical lifecycle
-----------------
    tracker = ExperimentTracker(cfg, run_name="hybrid_concat")
    tracker.log_params({"lr": 1e-4, "epochs": 100})
    for epoch in range(100):
        tracker.log_metrics({"train_loss": 0.3, "val_auc": 0.87}, step=epoch)
    tracker.log_artifact("results/predictions.csv")
    tracker.finish()
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class ExperimentTracker:
    """Thin wrapper around MLflow and WandB that reads settings from config.

    Args:
        cfg: Config DotDict with ``wandb`` and ``mlflow`` sections.
        run_name: Human-readable name for this run.
        tags: Optional dict of string tags (e.g. ``{"model": "hybrid"}``).
    """

    def __init__(
        self,
        cfg: Any,
        run_name: str,
        tags: Optional[dict[str, str]] = None,
    ) -> None:
        self.cfg = cfg
        self.run_name = run_name
        self.tags = tags or {}
        self._mlflow_run = None
        self._wandb_run = None
        self._params_logged: dict = {}

    # ── init helpers ────────────────────────────────────────────────────────

    def start(self, params: Optional[dict] = None) -> "ExperimentTracker":
        """Open MLflow and/or WandB runs. Call once before logging anything.

        Args:
            params: Hyperparameters to log immediately on start.

        Returns:
            Self, for chaining.
        """
        params = params or {}
        self._start_mlflow(params)
        self._start_wandb(params)
        self._params_logged = dict(params)
        return self

    def _start_mlflow(self, params: dict) -> None:
        if not getattr(self.cfg.mlflow, "enabled", False):
            return
        try:
            import mlflow  # type: ignore
            mlflow.set_tracking_uri(str(self.cfg.mlflow.tracking_uri))
            mlflow.set_experiment(str(self.cfg.mlflow.experiment_name))
            self._mlflow_run = mlflow.start_run(
                run_name=self.run_name,
                tags={**self.tags, "project": str(self.cfg.project.name)},
            )
            if params:
                mlflow.log_params(params)
            logger.info(
                "MLflow run started | id=%s | name=%s",
                self._mlflow_run.info.run_id,
                self.run_name,
            )
        except Exception as exc:
            logger.warning("MLflow init failed (continuing without it): %s", exc)

    def _start_wandb(self, params: dict) -> None:
        if not getattr(self.cfg.wandb, "enabled", False):
            return
        try:
            import wandb  # type: ignore
            self._wandb_run = wandb.init(
                project=str(self.cfg.wandb.project),
                entity=self.cfg.wandb.entity or None,
                name=self.run_name,
                config=params,
                tags=list(self.tags.values()),
                reinit=True,
            )
            logger.info("WandB run started | url=%s", self._wandb_run.url)
        except Exception as exc:
            logger.warning("WandB init failed (continuing without it): %s", exc)

    # ── logging API ─────────────────────────────────────────────────────────

    def log_params(self, params: dict) -> None:
        """Log hyperparameters. Call once; re-calling with new keys is fine."""
        self._params_logged.update(params)
        if self._mlflow_run is not None:
            try:
                import mlflow
                mlflow.log_params(params)
            except Exception as exc:
                logger.debug("MLflow log_params failed: %s", exc)
        if self._wandb_run is not None:
            try:
                self._wandb_run.config.update(params)
            except Exception as exc:
                logger.debug("WandB log_params failed: %s", exc)

    def log_metrics(self, metrics: dict[str, float], step: Optional[int] = None) -> None:
        """Log scalar metrics at an optional step (epoch, iteration, etc.).

        Args:
            metrics: Dict of metric_name → float value.
            step: Training step / epoch number. Optional.
        """
        if self._mlflow_run is not None:
            try:
                import mlflow
                mlflow.log_metrics(metrics, step=step)
            except Exception as exc:
                logger.debug("MLflow log_metrics failed: %s", exc)
        if self._wandb_run is not None:
            try:
                import wandb
                payload = dict(metrics)
                if step is not None:
                    payload["_step"] = step
                wandb.log(payload, step=step)
            except Exception as exc:
                logger.debug("WandB log failed: %s", exc)

    def log_artifact(self, path: str | Path, artifact_path: Optional[str] = None) -> None:
        """Upload a file or directory as an artifact.

        Args:
            path: Local file or directory to upload.
            artifact_path: Optional subdirectory within the run's artifact store.
        """
        path = Path(path)
        if not path.exists():
            logger.warning("Artifact not found, skipping: %s", path)
            return
        if self._mlflow_run is not None:
            try:
                import mlflow
                if path.is_dir():
                    mlflow.log_artifacts(str(path), artifact_path=artifact_path)
                else:
                    mlflow.log_artifact(str(path), artifact_path=artifact_path)
                logger.debug("MLflow artifact logged: %s", path)
            except Exception as exc:
                logger.debug("MLflow log_artifact failed: %s", exc)
        if self._wandb_run is not None:
            try:
                artifact = self._wandb_run.Artifact(
                    name=path.stem, type="result"
                )
                if path.is_dir():
                    artifact.add_dir(str(path))
                else:
                    artifact.add_file(str(path))
                self._wandb_run.log_artifact(artifact)
                logger.debug("WandB artifact logged: %s", path)
            except Exception as exc:
                logger.debug("WandB log_artifact failed: %s", exc)

    def set_tags(self, tags: dict[str, str]) -> None:
        """Attach string tags to the active run."""
        self.tags.update(tags)
        if self._mlflow_run is not None:
            try:
                import mlflow
                mlflow.set_tags(tags)
            except Exception as exc:
                logger.debug("MLflow set_tags failed: %s", exc)

    def finish(self) -> None:
        """Close MLflow and WandB runs. Always call this at the end."""
        if self._mlflow_run is not None:
            try:
                import mlflow
                mlflow.end_run()
            except Exception:
                pass
            self._mlflow_run = None
        if self._wandb_run is not None:
            try:
                import wandb
                wandb.finish()
            except Exception:
                pass
            self._wandb_run = None

    # ── context manager support ─────────────────────────────────────────────

    def __enter__(self) -> "ExperimentTracker":
        if self._mlflow_run is None and self._wandb_run is None:
            self.start()
        return self

    def __exit__(self, *_) -> None:
        self.finish()

    # ── convenience ─────────────────────────────────────────────────────────

    @property
    def mlflow_run_id(self) -> Optional[str]:
        """Return the MLflow run UUID, or None if MLflow is disabled."""
        if self._mlflow_run is not None:
            return self._mlflow_run.info.run_id
        return None

    def __repr__(self) -> str:
        return (
            f"ExperimentTracker(run_name={self.run_name!r}, "
            f"mlflow={'active' if self._mlflow_run else 'off'}, "
            f"wandb={'active' if self._wandb_run else 'off'})"
        )
