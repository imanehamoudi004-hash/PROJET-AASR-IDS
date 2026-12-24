"""Analyse des faux positifs et faux negatifs (etape 6).

Le rapport de modelisation donne des taux globaux ; ce module descend au niveau
des flux pour repondre a trois questions :

1. **Quelles familles produisent les fausses alertes ?** Un faux positif est un
   flux ``Normal`` predit comme attaque. On l'agrege par famille predite.
2. **Quelles attaques sont manquees ?** Un faux negatif est un flux d'attaque
   predit ``Normal``. On l'agrege par famille reelle.
3. **Quelles confusions subsistent entre attaques ?** On liste les paires
   (famille reelle, famille predite) les plus frequentes.

Les cas sont enrichis avec les variables brutes (duree, volumes, port, fenetres
TCP) pour formuler des hypotheses : scan lent, flux tronque, trafic chiffre,
label bruite. Le test n'est jamais utilise pour modifier le modele.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from ids.config import Config  # noqa: E402
from ids.utils import load_json, save_json  # noqa: E402

LOGGER = logging.getLogger(__name__)


# ------------------------------------------------------------------- contexte
def load_prediction_context(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, Any]]:
    """Charge predictions, flux bruts, classes et metadonnees du modele."""
    processed = cfg.paths["processed"]
    predictions_path = processed / "test_predictions.parquet"
    raw_path = processed / "test_raw.parquet"
    params_path = cfg.paths["artifacts"] / "best_params.json"

    for path in (predictions_path, raw_path, params_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Artefact manquant : {path}. Lancez scripts/run_models.py avant l'etape 6."
            )

    predictions = pd.read_parquet(predictions_path)
    raw = pd.read_parquet(raw_path)
    if len(predictions) != len(raw):
        raise ValueError(
            f"Predictions ({len(predictions)} lignes) et flux bruts ({len(raw)} lignes) "
            "ne sont pas alignes."
        )
    params = load_json(params_path)
    classes = list(params["classes"])
    return predictions, raw, classes, params


def _family(classes: list[str], index: int) -> str:
    return classes[int(index)] if 0 <= int(index) < len(classes) else "?"


# ------------------------------------------------------------------- synthese
def summarize_errors(
    predictions: pd.DataFrame,
    classes: list[str],
    top_confusions: int = 8,
) -> dict[str, Any]:
    """Agrege faux positifs, faux negatifs et confusions multi-classes."""
    y_true = predictions["y_true"].to_numpy(dtype=int)
    y_pred = predictions["y_pred"].to_numpy(dtype=int)
    normal_id = classes.index("Normal") if "Normal" in classes else 0

    fp_mask = (y_true == normal_id) & (y_pred != normal_id)
    fn_mask = (y_true != normal_id) & (y_pred == normal_id)
    attack_error_mask = (y_true != normal_id) & (y_pred != normal_id) & (y_true != y_pred)

    n_normal = int((y_true == normal_id).sum())
    n_attack = int((y_true != normal_id).sum())

    fp_by_predicted = (
        pd.Series([_family(classes, value) for value in y_pred[fp_mask]])
        .value_counts()
        .rename_axis("predicted_family")
        .reset_index(name="count")
    )
    fn_by_true = (
        pd.Series([_family(classes, value) for value in y_true[fn_mask]])
        .value_counts()
        .rename_axis("true_family")
        .reset_index(name="count")
    )

    confusions = (
        pd.DataFrame(
            {
                "true_family": [_family(classes, value) for value in y_true],
                "predicted_family": [_family(classes, value) for value in y_pred],
            }
        )
        .loc[lambda frame: frame["true_family"] != frame["predicted_family"]]
        .groupby(["true_family", "predicted_family"], observed=True)
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(top_confusions)
        .reset_index(drop=True)
    )

    rows: list[dict[str, Any]] = []
    for index, family in enumerate(classes):
        true_is = y_true == index
        rows.append(
            {
                "family": family,
                "support": int(true_is.sum()),
                "fn_to_normal": int((true_is & (y_pred == normal_id) & (index != normal_id)).sum()),
                "fp_from_normal": int(((y_true == normal_id) & (y_pred == index) & (index != normal_id)).sum()),
                "attack_misclass": int((true_is & (y_pred != normal_id) & (y_pred != index)).sum()),
                "recall": float((true_is & (y_pred == index)).sum() / max(int(true_is.sum()), 1)),
            }
        )
    per_family = pd.DataFrame(rows)

    return {
        "n_normal": n_normal,
        "n_attack": n_attack,
        "false_positives": int(fp_mask.sum()),
        "false_negatives": int(fn_mask.sum()),
        "attack_misclass": int(attack_error_mask.sum()),
        "fp_rate": float(fp_mask.sum() / max(n_normal, 1)),
        "fn_rate": float(fn_mask.sum() / max(n_attack, 1)),
        "fp_by_predicted": fp_by_predicted,
        "fn_by_true": fn_by_true,
        "confusions": confusions,
        "per_family": per_family,
    }


# ---------------------------------------------------------------- cas detailles
def _raw_feature_columns(cfg: Config, raw: pd.DataFrame) -> list[str]:
    configured = list(cfg.get("evaluation.error_features", []))
    if not configured:
        configured = [
            "Flow Duration",
            "Total Fwd Packets",
            "Total Backward Packets",
            "Destination Port",
        ]
    return [column for column in configured if column in raw.columns]


def extract_error_cases(
    predictions: pd.DataFrame,
    raw: pd.DataFrame,
    classes: list[str],
    cfg: Config,
) -> pd.DataFrame:
    """Echantillonne des cas FP, FN et attaque->attaque, avec variables brutes."""
    y_true = predictions["y_true"].to_numpy(dtype=int)
    y_pred = predictions["y_pred"].to_numpy(dtype=int)
    normal_id = classes.index("Normal") if "Normal" in classes else 0
    max_cases = int(cfg.get("evaluation.error_cases", 20))

    proba_columns = [f"p_{name}" for name in classes if f"p_{name}" in predictions.columns]
    confidence = predictions[proba_columns].max(axis=1).to_numpy() if proba_columns else np.ones(len(predictions))
    normal_column = f"p_{classes[normal_id]}" if f"p_{classes[normal_id]}" in predictions.columns else None
    p_normal = predictions[normal_column].to_numpy() if normal_column else np.zeros(len(predictions))

    features = _raw_feature_columns(cfg, raw)
    cases = pd.DataFrame(
        {
            "index": np.arange(len(predictions)),
            "true_family": [_family(classes, value) for value in y_true],
            "predicted_family": [_family(classes, value) for value in y_pred],
            "confidence": confidence,
            "p_normal": p_normal,
        }
    )
    for column in features:
        cases[column] = raw[column].to_numpy()

    fp = cases.loc[(y_true == normal_id) & (y_pred != normal_id)].sort_values(
        "confidence", ascending=False
    ).head(max_cases)
    fn = cases.loc[(y_true != normal_id) & (y_pred == normal_id)].sort_values(
        "p_normal", ascending=False
    ).head(max_cases)
    attack_mix = cases.loc[
        (y_true != normal_id) & (y_pred != normal_id) & (y_true != y_pred)
    ].sort_values("confidence", ascending=False).head(max_cases)

    fp = fp.assign(case_type="faux_positif")
    fn = fn.assign(case_type="faux_negatif")
    attack_mix = attack_mix.assign(case_type="confusion_attaque")
    combined = pd.concat([fp, fn, attack_mix], ignore_index=True)
    return combined


# --------------------------------------------------------------------- figures
def _save(fig: plt.Figure, path: Path, dpi: int = 150) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    LOGGER.info("Figure enregistree : %s", path.name)
    return path


def plot_error_analysis(
    summary: dict[str, Any],
    cases: pd.DataFrame,
    path: Path,
    dpi: int = 150,
) -> Path:
    """Deux panneaux : erreurs par famille et confiance des cas erronees."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    per_family = summary["per_family"].set_index("family")
    order = per_family["support"].sort_values(ascending=True).index
    positions = np.arange(len(order))
    axes[0].barh(positions - 0.2, per_family.loc[order, "fn_to_normal"], height=0.4, label="FN (attaque -> Normal)")
    axes[0].barh(positions + 0.2, per_family.loc[order, "fp_from_normal"], height=0.4, label="FP (Normal -> attaque)")
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(order)
    axes[0].set_xlabel("Nombre de flux")
    axes[0].set_title("Erreurs operationnelles par famille")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="x", alpha=0.3)

    if not cases.empty:
        sns.boxplot(
            data=cases,
            x="case_type",
            y="confidence",
            ax=axes[1],
            color="#90caf9",
            fliersize=2,
        )
        axes[1].set_xlabel("")
        axes[1].set_ylabel("Confiance de la classe predite")
        axes[1].set_title("Confiance des cas mal classes")
        axes[1].tick_params(axis="x", rotation=12)
        axes[1].grid(axis="y", alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, "Aucun cas errone", ha="center", va="center")
        axes[1].axis("off")

    fig.tight_layout()
    return _save(fig, path, dpi=dpi)


# ---------------------------------------------------------------------- rapport
def _markdown_table(frame: pd.DataFrame, columns: list[str], float_format: str = "{:.4f}") -> str:
    if frame.empty:
        return "_Aucune ligne._\n"
    header = "| " + " | ".join(columns) + " |\n"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |\n"
    lines = []
    for _, row in frame[columns].iterrows():
        cells = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                cells.append(float_format.format(value))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return header + separator + "\n".join(lines) + "\n"


def write_error_report(
    summary: dict[str, Any],
    cases: pd.DataFrame,
    dataset_origin: str,
    path: Path,
) -> Path:
    lines = [
        "# Analyse des faux positifs et faux negatifs - AASR-IDS",
        "",
        f"**Origine des donnees** : `{dataset_origin}`",
        "",
        "## 1. Vue operationnelle",
        "",
        f"- Flux normaux : **{summary['n_normal']}**",
        f"- Flux d'attaque : **{summary['n_attack']}**",
        f"- Faux positifs (Normal -> attaque) : **{summary['false_positives']}** "
        f"({summary['fp_rate']:.4%})",
        f"- Faux negatifs (attaque -> Normal) : **{summary['false_negatives']}** "
        f"({summary['fn_rate']:.4%})",
        f"- Confusions attaque -> autre attaque : **{summary['attack_misclass']}**",
        "",
        "## 2. Faux positifs par famille predite",
        "",
        _markdown_table(summary["fp_by_predicted"], ["predicted_family", "count"]),
        "## 3. Faux negatifs par famille reelle",
        "",
        _markdown_table(summary["fn_by_true"], ["true_family", "count"]),
        "## 4. Confusions les plus frequentes",
        "",
        _markdown_table(summary["confusions"], ["true_family", "predicted_family", "count"]),
        "## 5. Erreurs par famille",
        "",
        _markdown_table(
            summary["per_family"],
            ["family", "support", "fn_to_normal", "fp_from_normal", "attack_misclass", "recall"],
        ),
        "## 6. Cas representatifs",
        "",
    ]

    if not cases.empty:
        shown = cases.head(12).copy()
        columns = [
            "index",
            "case_type",
            "true_family",
            "predicted_family",
            "confidence",
            "p_normal",
        ] + [column for column in cases.columns if column not in {
            "index", "case_type", "true_family", "predicted_family", "confidence", "p_normal"
        }]
        lines.append(_markdown_table(shown, columns))
    else:
        lines.append("_Aucun cas errone : verifier qu'il ne s'agit pas d'un artefact de test._\n")

    lines.extend(
        [
            "## 7. Lecture et hypotheses",
            "",
            "- Un **faux positif** sur un flux de production peut interrompre un service",
            "  en mode IPS : il doit etre qualifie avant tout blocage.",
            "- Un **faux negatif** sur `Bot` ou `Infiltration` laisse une persistence ou",
            "  un mouvement lateral : ces familles doivent etre surveillees meme si le",
            "  F1 macro global est bon.",
            "- Verifier pour chaque cas : duree tres courte (scan), volume asymetrique",
            "  (exfiltration), port applicatif standard (trafic chiffre), label douteux",
            "  (frontiere incertaine).",
            "- Les cas sont anonymises : aucune IP ni timestamp n'est affiche.",
            "",
            "> Origine des donnees : `dataset_origin` (voir `explain_summary.json`).",
            "> Les resultats ne valent que pour l'echantillon et le split evalues.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Rapport d'erreurs ecrit : %s", path)
    return path


# ------------------------------------------------------------------------ main
def run_error_analysis(cfg: Config, dataset_origin: str = "unknown") -> dict[str, Any]:
    """Execute l'analyse FP/FN et ecrit tableaux, figure et rapport."""
    predictions, raw, classes, params = load_prediction_context(cfg)
    top_confusions = int(cfg.get("evaluation.top_confusions", 8))
    summary = summarize_errors(predictions, classes, top_confusions=top_confusions)
    cases = extract_error_cases(predictions, raw, classes, cfg)

    tables = cfg.paths["tables"]
    figures = cfg.paths["figures"]
    report_path = cfg.paths["models"] / "error_analysis.md"
    tables.mkdir(parents=True, exist_ok=True)

    summary["fp_by_predicted"].to_csv(tables / "error_fp_by_family.csv", index=False)
    summary["fn_by_true"].to_csv(tables / "error_fn_by_family.csv", index=False)
    summary["confusions"].to_csv(tables / "error_confusions.csv", index=False)
    summary["per_family"].to_csv(tables / "error_per_family.csv", index=False)
    cases.to_csv(tables / "error_cases.csv", index=False)

    payload = {
        key: value
        for key, value in summary.items()
        if not isinstance(value, pd.DataFrame)
    }
    payload["dataset_origin"] = dataset_origin
    payload["best_model"] = params.get("best_model")
    payload["n_cases"] = int(len(cases))
    payload["figure"] = str(figures / "13_error_analysis.png")
    save_json(payload, tables / "error_analysis_summary.json")

    plot_error_analysis(
        summary,
        cases,
        figures / "13_error_analysis.png",
        dpi=int(cfg.get("eda.figure_dpi", 150)),
    )
    write_error_report(summary, cases, dataset_origin, report_path)

    LOGGER.info(
        "Erreurs : %d FP (%.4f%%), %d FN (%.4f%%), %d confusions attaque",
        summary["false_positives"],
        100 * summary["fp_rate"],
        summary["false_negatives"],
        100 * summary["fn_rate"],
        summary["attack_misclass"],
    )
    return {
        "summary": summary,
        "cases": cases,
        "paths": {
            "cases": tables / "error_cases.csv",
            "summary": tables / "error_analysis_summary.json",
            "figure": figures / "13_error_analysis.png",
            "report": report_path,
        },
    }
