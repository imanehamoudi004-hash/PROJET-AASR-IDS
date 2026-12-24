"""Service d'inference : lecture d'un CSV, scoring, alertes et resume (etape 7).

Ce module est l'interface utilisee par la CLI (``ids-aasr score``) et par
``scripts/run_inference.py``. Il ne contient pas de logique de modele : il
enchaine ``FlowScorer`` et les emetteurs d'alertes, puis ecrit des artefacts
traçables.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from ids.config import Config
from ids.data.load import read_csv_robust
from ids.deploy.alerts import (
    predictions_to_alerts,
    send_alerts,
    write_cef,
)
from ids.deploy.inference import FlowScorer
from ids.utils import save_json

LOGGER = logging.getLogger(__name__)


def run_inference(
    cfg: Config,
    input_path: str | Path,
    *,
    output_path: str | Path | None = None,
    cef_path: str | Path | None = None,
    threshold: float | None = None,
    limit: int | None = None,
    send: bool = False,
    syslog_host: str | None = None,
    syslog_port: int | None = None,
    syslog_protocol: str | None = None,
    include_normal: bool = True,
) -> dict[str, Any]:
    """Score un CSV de flux et ecrit predictions, alertes CEF et resume."""
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Fichier d'entree introuvable : {input_path}")

    frame = read_csv_robust(input_path)
    if limit is not None and limit > 0:
        frame = frame.head(limit)
    if frame.empty:
        raise ValueError(f"Aucun flux a scorer dans {input_path}.")

    scorer = FlowScorer.from_artifacts(cfg, threshold=threshold)
    result = scorer.score_frame(frame)

    deployment_dir = cfg.paths["deployment"]
    deployment_dir.mkdir(parents=True, exist_ok=True)
    output_path = Path(output_path) if output_path else deployment_dir / "predictions.csv"
    cef_path = Path(cef_path) if cef_path else deployment_dir / "alerts.cef"
    summary_path = deployment_dir / "inference_summary.json"

    predictions = result.predictions
    if not include_normal:
        predictions = predictions[predictions["is_alert"]].reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)

    alerts = predictions_to_alerts(
        result.predictions,
        model_name=result.metadata.model_name,
        threshold=result.metadata.threshold,
        dataset_origin=result.metadata.dataset_origin,
        sensor=str(cfg.get("deployment.sensor_name", "aasr-sensor")),
    )
    write_cef(alerts, cef_path, **dict(cfg.get("deployment.cef") or {}))

    host = syslog_host or cfg.get("deployment.syslog.host")
    sent = 0
    if send:
        if not host:
            LOGGER.warning("Envoi Syslog demande mais aucun hote configure : envoi ignore.")
        else:
            sent = send_alerts(
                alerts,
                host=str(host),
                port=int(syslog_port or cfg.get("deployment.syslog.port", 514)),
                protocol=str(syslog_protocol or cfg.get("deployment.syslog.protocol", "udp")),
                hostname=str(cfg.get("deployment.syslog.hostname") or ""),
                facility=int(cfg.get("deployment.syslog.facility", 1)),
                timeout=float(cfg.get("deployment.syslog.timeout", 3.0)),
                **dict(cfg.get("deployment.cef") or {}),
            )

    summary = {
        "dataset_origin": result.metadata.dataset_origin,
        "input": str(input_path),
        "model": result.metadata.as_dict(),
        "n_rows": result.n_rows,
        "n_alerts": result.n_alerts,
        "alert_rate": result.n_alerts / result.n_rows if result.n_rows else 0.0,
        "latency_ms_per_flow": result.latency_ms_per_flow,
        "flows_per_second": 1000.0 / result.latency_ms_per_flow
        if result.latency_ms_per_flow > 0
        else None,
        "alerts_by_family": (
            result.alerts["alert_family"].value_counts().to_dict()
            if result.n_alerts
            else {}
        ),
        "syslog_sent": sent,
        "paths": {
            "predictions": str(output_path),
            "cef": str(cef_path),
            "summary": str(summary_path),
        },
    }
    save_json(summary, summary_path)
    LOGGER.info(
        "%d flux scores, %d alerte(s), %.3f ms/flux, sorties dans %s",
        result.n_rows,
        result.n_alerts,
        result.latency_ms_per_flow,
        deployment_dir,
    )
    return summary


def score_dataframe(
    cfg: Config,
    frame: pd.DataFrame,
    *,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Score un DataFrame deja en memoire (tests, notebooks, API)."""
    scorer = FlowScorer.from_artifacts(cfg, threshold=threshold)
    result = scorer.score_frame(frame)
    return {
        "predictions": result.predictions,
        "metadata": result.metadata.as_dict(),
        "n_rows": result.n_rows,
        "n_alerts": result.n_alerts,
        "latency_ms_per_flow": result.latency_ms_per_flow,
    }
