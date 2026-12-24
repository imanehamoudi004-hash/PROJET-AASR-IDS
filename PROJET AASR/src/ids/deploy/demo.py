"""Demonstration de bout en bout du deploiement (etape 7).

Le script rejoue le modele sauvegarde sur un echantillon du **test brut** :
il verifie que la chaine d'inference (schema, pretraitement, seuil, alertes)
fonctionne hors du notebook, puis ecrit un rapport et la figure d'architecture.

Attention : les flux viennent du jeu de test deja utilise a l'etape 5. Les
metriques ci-dessous mesurent le **transfert du seuil** sur un echantillon,
pas la performance operationnelle sur le trafic d'une organisation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from ids.config import Config
from ids.deploy.alerts import format_cef, predictions_to_alerts, write_cef
from ids.deploy.architecture import draw_deployment_architecture
from ids.deploy.inference import FlowScorer
from ids.utils import save_json, stratified_subsample_indices

LOGGER = logging.getLogger(__name__)


def _load_sample(cfg: Config, rows: int | None) -> pd.DataFrame:
    path = cfg.paths["processed"] / "test_raw.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Split brut introuvable : {path}. Lancez scripts/run_preprocess.py puis "
            "scripts/run_models.py."
        )
    raw = pd.read_parquet(path)
    if "label_family" not in raw.columns:
        raise ValueError("Le split brut ne contient pas label_family.")
    seed = int(cfg.get("project.random_state", 42))
    indices = stratified_subsample_indices(raw["label_family"].to_numpy(), rows, seed)
    return raw.iloc[indices].reset_index(drop=True)


def _binary_metrics(y_attack, pred_alert) -> dict[str, float]:
    tp = int((y_attack & pred_alert).sum())
    fp = int((~y_attack & pred_alert).sum())
    fn = int((y_attack & ~pred_alert).sum())
    tn = int((~y_attack & ~pred_alert).sum())
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "fpr": fpr,
        "recall": recall,
        "precision": precision,
        "alerts_per_million": fpr * 1_000_000,
    }


def _per_family(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    frame["true_family"] = frame["true_family"].astype(str)
    rows = []
    for family, group in frame.groupby("true_family", sort=False):
        support = int(len(group))
        alerts = int(group["is_alert"].sum())
        rows.append(
            {
                "family": family,
                "support": support,
                "alerts": alerts,
                "recall": alerts / support if support else 0.0,
                "mean_attack_probability": float(group["attack_probability"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("support", ascending=False)


def _confusions(predictions: pd.DataFrame, top: int = 8) -> pd.DataFrame:
    alerts = predictions[predictions["is_alert"]].copy()
    if alerts.empty:
        return pd.DataFrame(columns=["true_family", "alert_family", "count"])
    attacks = alerts[
        (alerts["true_family"] != "Normal")
        & (alerts["true_family"] != alerts["alert_family"])
    ]
    if attacks.empty:
        return pd.DataFrame(columns=["true_family", "alert_family", "count"])
    counts = (
        attacks.groupby(["true_family", "alert_family"]).size().reset_index(name="count")
    )
    counts = counts.sort_values("count", ascending=False).head(top).reset_index(drop=True)
    return counts


def _write_report(
    path: Path,
    *,
    summary: dict[str, Any],
    per_family: pd.DataFrame,
    confusions: pd.DataFrame,
    cef_sample: str | None,
) -> Path:
    metrics = summary["metrics"]
    metadata = summary["model"]
    synthetic = summary["dataset_origin"] == "SYNTHETIC_DEMO"
    lines = [
        "# Deploiement - demonstration d'inference",
        "",
        f"**Origine des donnees** : `{summary['dataset_origin']}`",
        "",
        (
            "> Echantillon du **test** deja utilise a l'etape 5. Les metriques "
            "mesurent le transfert du seuil, pas la performance en production."
            if synthetic
            else "> Echantillon du test, pour valider la chaine d'inference."
        ),
        "",
        "## Configuration",
        "",
        f"- Modele : `{metadata['model_name']}`",
        f"- Seuil de decision : **{metadata['threshold']:.4f}** "
        f"(FPR cible : {metadata['target_fpr'] if metadata['target_fpr'] is not None else 'n/a'})",
        f"- Variables du modele : {metadata['n_features']} "
        f"(entree du preprocesseur : {metadata.get('n_input_features', metadata['n_features'])})",
        f"- Classes : {', '.join(metadata['classes'])}",
        f"- Flux scores : {summary['n_rows']}",
        f"- Latence : **{summary['latency_ms_per_flow']:.3f} ms/flux** "
        f"({summary['flows_per_second']:.0f} flux/s)",
        "",
        "## Resultats au seuil de production",
        "",
        "| Indicateur | Valeur |",
        "|---|---|",
        f"| Alertes emises | {summary['n_alerts']} |",
        f"| Vrais positifs / faux positifs | {metrics['tp']} / {metrics['fp']} |",
        f"| Faux negatifs / vrais negatifs | {metrics['fn']} / {metrics['tn']} |",
        f"| FPR | {metrics['fpr']:.4f} |",
        f"| Rappel d'attaque | {metrics['recall']:.4f} |",
        f"| Precision d'attaque | {metrics['precision']:.4f} |",
        f"| Alertes par million de flux normaux | {metrics['alerts_per_million']:.0f} |",
        "",
        "## Taux d'alerte par famille",
        "",
        "Pour la famille `Normal`, la colonne *Alertes* compte les faux positifs : "
        "un taux nul est le resultat attendu.",
        "",
        "| Famille | Support | Alertes | Taux d'alerte | Probabilite moyenne |",
        "|---|---|---|---|---|",
    ]
    for row in per_family.itertuples(index=False):
        lines.append(
            f"| {row.family} | {row.support} | {row.alerts} | {row.recall:.4f} | "
            f"{row.mean_attack_probability:.4f} |"
        )

    lines.extend(["", "## Confusions attaque -> attaque", ""])
    if confusions.empty:
        lines.append("Aucune confusion attaque -> attaque dans cet echantillon.")
    else:
        lines.extend(
            [
                "| Famille reelle | Famille alertee | Nombre |",
                "|---|---|---|",
                *[
                    f"| {row.true_family} | {row.alert_family} | {row.count} |"
                    for row in confusions.itertuples(index=False)
                ],
            ]
        )

    lines.extend(
        [
            "",
            "## Alerte CEF",
            "",
            "Exemple d'evenement pret pour le SIEM (les champs de contexte sont "
            "issus des colonnes brutes, jamais du modele) :",
            "",
            "```text",
            cef_sample or "Aucune alerte a formater.",
            "```",
            "",
            "## Lecture critique",
            "",
            "- Le seuil de production provient du point de fonctionnement de l'etape 5.",
            "  Il doit etre revalide sur le trafic reel avant tout blocage.",
            "- Un echantillon du test ne remplace pas une phase miroir : la "
            "distribution du trafic de l'organisation differe du banc d'essai.",
            "- L'inference est stateless et sans reentrainement ; le debit est limite "
            "par la capture et CICFlowMeter, pas par le modele.",
            "- La qualification humaine des faux positifs alimente la boucle de "
            "reentrainement (figure F17).",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_deployment_demo(
    cfg: Config,
    *,
    rows: int | None = None,
    sample_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute la demonstration, ecrit les artefacts et retourne un resume."""
    deployment_dir = cfg.paths["deployment"]
    deployment_dir.mkdir(parents=True, exist_ok=True)

    raw = _load_sample(cfg, rows)
    scorer = FlowScorer.from_artifacts(cfg)
    result = scorer.score_frame(raw)

    predictions = result.predictions.copy()
    predictions["true_family"] = raw["label_family"].astype(str).to_numpy()
    y_attack = (predictions["true_family"] != "Normal").to_numpy()
    pred_alert = predictions["is_alert"].to_numpy()
    metrics = _binary_metrics(y_attack, pred_alert)
    per_family = _per_family(predictions)
    confusions = _confusions(predictions)

    alerts = predictions_to_alerts(
        predictions,
        model_name=result.metadata.model_name,
        threshold=result.metadata.threshold,
        dataset_origin=result.metadata.dataset_origin,
        sensor=str(cfg.get("deployment.sensor_name", "aasr-sensor")),
    )
    cef_kwargs = dict(cfg.get("deployment.cef") or {})
    cef_file = write_cef(alerts, deployment_dir / "alerts_sample.cef", **cef_kwargs)
    cef_sample = format_cef(alerts[0], **cef_kwargs) if alerts else None

    predictions_file = (
        Path(sample_path) if sample_path else deployment_dir / "predictions_sample.csv"
    )
    predictions_file.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(predictions_file, index=False)
    per_family.to_csv(deployment_dir / "per_family_alerts.csv", index=False)
    confusions.to_csv(deployment_dir / "confusions_alerts.csv", index=False)

    figure = draw_deployment_architecture(
        cfg, cfg.paths["figures"] / "17_deployment_architecture.png"
    )

    summary: dict[str, Any] = {
        "dataset_origin": result.metadata.dataset_origin,
        "model": result.metadata.as_dict(),
        "n_rows": result.n_rows,
        "n_alerts": result.n_alerts,
        "latency_ms_per_flow": result.latency_ms_per_flow,
        "flows_per_second": 1000.0 / result.latency_ms_per_flow,
        "metrics": metrics,
        "per_family": per_family.to_dict(orient="records"),
        "paths": {
            "predictions": str(predictions_file),
            "cef": str(cef_file),
            "figure": str(figure),
            "report": str(deployment_dir / "deployment_report.md"),
            "summary": str(deployment_dir / "deployment_demo.json"),
        },
    }
    report = _write_report(
        deployment_dir / "deployment_report.md",
        summary=summary,
        per_family=per_family,
        confusions=confusions,
        cef_sample=cef_sample,
    )
    summary["paths"]["report"] = str(report)
    save_json(summary, deployment_dir / "deployment_demo.json")

    LOGGER.info(
        "Demonstration terminee : %d flux, %d alertes, FPR=%.4f, rappel=%.4f",
        result.n_rows,
        result.n_alerts,
        metrics["fpr"],
        metrics["recall"],
    )
    return summary
