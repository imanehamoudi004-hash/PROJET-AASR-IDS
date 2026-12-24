"""Evaluation orientee securite : par classe, FPR, PR-AUC, seuil, latence.

Metriques principales
---------------------
- F1 macro et weighted, precision/rappel macro.
- Precision, rappel, F1, support, FPR et FNR **par famille**.
- PR-AUC et ROC-AUC one-vs-rest par famille, puis moyenne macro.
- Vue binaire Normal vs Attaque : FPR global, rappel d'attaque, alertes par
  million de flux, courbe FPR/rappel et choix d'un point de fonctionnement.
- Temps d'inference par flux (modele seul, puis preprocesseur + modele).

L'evaluation ne modifie jamais le modele ni les donnees : elle lit le test une
seule fois, apres que les hyperparametres ont ete choisis sur le train.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

from ids.config import Config  # noqa: E402

LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------- metrics
def align_probabilities(model: Any, X: np.ndarray, n_classes: int) -> np.ndarray:
    """Aligne les colonnes de probabilite sur les identifiants 0..n-1."""
    raw = np.asarray(model.predict_proba(X), dtype=np.float64)
    aligned = np.zeros((len(X), n_classes), dtype=np.float64)
    classes = np.asarray(getattr(model, "classes_", np.arange(raw.shape[1])))
    for column, cls in enumerate(classes):
        cls_id = int(cls)
        if 0 <= cls_id < n_classes:
            aligned[:, cls_id] = raw[:, column]
    return aligned


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
    class_names: list[str],
    normal_id: int = 0,
) -> dict[str, Any]:
    """Calcule les metriques globales, par classe et binaires."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = np.arange(len(class_names))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    per_class_rows: list[dict[str, Any]] = []
    for index, name in enumerate(class_names):
        tp = float(matrix[index, index])
        fn = float(matrix[index, :].sum() - tp)
        fp = float(matrix[:, index].sum() - tp)
        tn = float(matrix.sum() - tp - fn - fp)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
        fnr = fn / (fn + tp) if (fn + tp) > 0 else float("nan")

        positives = (y_true == labels[index]).astype(int)
        if 0 < positives.sum() < len(positives):
            pr_auc = float(average_precision_score(positives, proba[:, index]))
            try:
                roc_auc = float(roc_auc_score(positives, proba[:, index]))
            except ValueError:
                roc_auc = float("nan")
        else:
            pr_auc = float("nan")
            roc_auc = float("nan")

        per_class_rows.append(
            {
                "family": name,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
                "fpr": fpr,
                "fnr": fnr,
                "pr_auc": pr_auc,
                "roc_auc": roc_auc,
            }
        )
    per_class = pd.DataFrame(per_class_rows)

    y_binary = (y_true != normal_id).astype(int)
    y_binary_pred = (y_pred != normal_id).astype(int)
    p_attack = 1.0 - proba[:, normal_id] if 0 <= normal_id < proba.shape[1] else np.zeros(len(y_true))

    fp = int(((y_binary == 0) & (y_binary_pred == 1)).sum())
    tn = int(((y_binary == 0) & (y_binary_pred == 0)).sum())
    n_normal = int((y_binary == 0).sum())
    n_attack = int((y_binary == 1).sum())
    binary_fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    binary_recall = float(((y_binary == 1) & (y_binary_pred == 1)).sum() / max(n_attack, 1))
    binary_precision = (
        float(((y_binary == 1) & (y_binary_pred == 1)).sum() / max(int(y_binary_pred.sum()), 1))
        if y_binary_pred.sum()
        else 0.0
    )
    alerts_per_million = float(fp / n_normal * 1e6) if n_normal else float("nan")

    if 0 < y_binary.sum() < len(y_binary):
        binary_pr_auc = float(average_precision_score(y_binary, p_attack))
        binary_roc_auc = float(roc_auc_score(y_binary, p_attack))
    else:
        binary_pr_auc = float("nan")
        binary_roc_auc = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "f1_macro": float(np.mean(f1)),
        "f1_weighted": float(
            precision_recall_fscore_support(
                y_true, y_pred, labels=labels, average="weighted", zero_division=0
            )[2]
        ),
        "pr_auc_macro": float(np.nanmean(per_class["pr_auc"])),
        "roc_auc_macro": float(np.nanmean(per_class["roc_auc"])),
        "fpr_macro": float(np.nanmean(per_class["fpr"])),
        "binary_fpr": binary_fpr,
        "binary_recall": binary_recall,
        "binary_precision": binary_precision,
        "binary_pr_auc": binary_pr_auc,
        "binary_roc_auc": binary_roc_auc,
        "alerts_per_million": alerts_per_million,
        "n_samples": int(len(y_true)),
        "n_normal": n_normal,
        "n_attack": n_attack,
        "confusion_matrix": matrix,
        "per_class": per_class,
        "y_binary": y_binary,
        "p_attack": p_attack,
    }


# ------------------------------------------------------------------ thresholds
def threshold_table(
    y_binary: np.ndarray,
    p_attack: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """FPR, rappel et alertes pour chaque seuil de probabilite d'attaque."""
    y_binary = np.asarray(y_binary).astype(int)
    p_attack = np.asarray(p_attack)
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    n_normal = max(int((y_binary == 0).sum()), 1)
    n_attack = max(int((y_binary == 1).sum()), 1)
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        predicted = (p_attack >= threshold).astype(int)
        tp = int(((y_binary == 1) & (predicted == 1)).sum())
        fp = int(((y_binary == 0) & (predicted == 1)).sum())
        fn = int(((y_binary == 1) & (predicted == 0)).sum())
        tn = int(((y_binary == 0) & (predicted == 0)).sum())
        rows.append(
            {
                "threshold": float(threshold),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "fpr": fp / n_normal,
                "recall": tp / n_attack,
                "precision": tp / max(tp + fp, 1),
                "alerts_per_million": fp / n_normal * 1e6,
            }
        )
    return pd.DataFrame(rows)


def choose_operating_point(table: pd.DataFrame, cfg: Config) -> dict[str, Any]:
    """Choisit un seuil selon un rappel minimal ou un FPR maximal."""
    target_recall = cfg.get("evaluation.target_recall")
    target_fpr = float(cfg.get("evaluation.target_fpr", 0.001))

    if target_recall is not None:
        eligible = table[table["recall"] >= float(target_recall)]
        if not eligible.empty:
            row = eligible.sort_values("threshold", ascending=False).iloc[0]
            return {
                "rule": "recall_minimal",
                "target": float(target_recall),
                **row.to_dict(),
            }
        row = table.sort_values("recall", ascending=False).iloc[0]
        return {"rule": "recall_minimal_non_atteint", "target": float(target_recall), **row.to_dict()}

    eligible = table[table["fpr"] <= target_fpr]
    if not eligible.empty:
        row = eligible.sort_values("threshold").iloc[0]
        return {"rule": "fpr_maximal", "target": target_fpr, **row.to_dict()}
    row = table.sort_values("fpr").iloc[0]
    return {"rule": "fpr_maximal_non_atteint", "target": target_fpr, **row.to_dict()}


# --------------------------------------------------------------------- latency
def measure_inference(model: Any, X: np.ndarray, batch_size: int = 1024) -> dict[str, Any]:
    """Temps de prediction du modele seul, par lots (cache chaud)."""
    if len(X) == 0:
        return {"n_flows": 0, "seconds": 0.0, "ms_per_flow": float("nan"), "flows_per_second": float("nan")}
    model.predict(X[: min(batch_size, len(X))])  # warm-up
    start = time.perf_counter()
    for begin in range(0, len(X), batch_size):
        model.predict(X[begin : begin + batch_size])
    elapsed = time.perf_counter() - start
    return {
        "n_flows": int(len(X)),
        "seconds": elapsed,
        "ms_per_flow": elapsed / len(X) * 1000,
        "flows_per_second": len(X) / elapsed if elapsed > 0 else float("nan"),
    }


def measure_end_to_end(
    preprocessor: Any,
    model: Any,
    raw_frame: pd.DataFrame,
    all_features: list[str],
    selected_features: list[str],
    batch_size: int = 1024,
) -> dict[str, Any]:
    """Temps preprocesseur + modele sur des flux bruts (colonnes d'origine)."""
    if len(raw_frame) == 0:
        return {"n_flows": 0, "seconds": 0.0, "ms_per_flow": float("nan")}
    values = raw_frame[all_features]
    preprocessor.transform(values.iloc[: min(batch_size, len(values))])  # warm-up
    start = time.perf_counter()
    for begin in range(0, len(values), batch_size):
        chunk = values.iloc[begin : begin + batch_size]
        transformed = preprocessor.transform(chunk)
        model.predict_proba(transformed[:, [all_features.index(f) for f in selected_features]])
    elapsed = time.perf_counter() - start
    return {
        "n_flows": int(len(values)),
        "seconds": elapsed,
        "ms_per_flow": elapsed / len(values) * 1000,
        "flows_per_second": len(values) / elapsed if elapsed > 0 else float("nan"),
    }


# ---------------------------------------------------------------------- figures
def _save(fig: plt.Figure, path: Path, dpi: int = 150) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    LOGGER.info("Figure enregistree : %s", path.name)
    return path


def plot_confusion(
    matrix: np.ndarray,
    class_names: list[str],
    path: Path,
    dpi: int = 150,
    title: str = "Matrice de confusion (normalisee par ligne)",
) -> Path:
    normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0,
        vmax=1,
        ax=ax,
    )
    ax.set_xlabel("Famille predite")
    ax.set_ylabel("Famille reelle")
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, path, dpi=dpi)


def plot_pr_curves(
    y_true: np.ndarray,
    proba: np.ndarray,
    class_names: list[str],
    path: Path,
    dpi: int = 150,
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for index, name in enumerate(class_names):
        positives = (np.asarray(y_true) == index).astype(int)
        if positives.sum() == 0:
            continue
        precision, recall, _ = precision_recall_curve(positives, proba[:, index])
        ap = average_precision_score(positives, proba[:, index])
        ax.plot(recall, precision, linewidth=1.4, label=f"{name} (AP={ap:.3f})")
    ax.set_xlabel("Rappel")
    ax.set_ylabel("Precision")
    ax.set_title("Courbes precision-rappel par famille (test)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, path, dpi=dpi)


def plot_threshold_tradeoff(
    table: pd.DataFrame,
    operating_point: dict[str, Any],
    path: Path,
    dpi: int = 150,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fpr = np.clip(table["fpr"].to_numpy(), 1e-6, 1.0)
    axes[0].plot(fpr, table["recall"], color="#1565c0", linewidth=1.6)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("FPR (echelle log)")
    axes[0].set_ylabel("Rappel d'attaque")
    axes[0].set_title("Compromis FPR / rappel")
    axes[0].axvline(max(float(operating_point.get("fpr", 0.0)), 1e-6), color="#c62828", linestyle="--")
    axes[0].grid(alpha=0.3)

    axes[1].plot(table["threshold"], table["alerts_per_million"], color="#6a1b9a", linewidth=1.6)
    axes[1].axvline(float(operating_point.get("threshold", 0.5)), color="#c62828", linestyle="--")
    axes[1].set_xlabel("Seuil de probabilite d'attaque")
    axes[1].set_ylabel("Fausses alertes / million de flux normaux")
    axes[1].set_title("Charge d'alertes selon le seuil")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, path, dpi=dpi)


def plot_model_comparison(comparison: pd.DataFrame, path: Path, dpi: int = 150) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    frame = comparison.sort_values("cv_f1_macro_mean", ascending=False)
    positions = np.arange(len(frame))
    ax.bar(
        positions,
        frame["cv_f1_macro_mean"],
        yerr=frame.get("cv_f1_macro_std", 0),
        capsize=4,
        color="#1565c0",
        alpha=0.85,
        label="CV train (F1 macro)",
    )
    if "test_f1_macro" in frame.columns:
        ax.scatter(positions, frame["test_f1_macro"], color="#c62828", zorder=3, label="Test F1 macro")
    ax.set_xticks(positions)
    ax.set_xticklabels(frame["model"], rotation=15)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 macro")
    ax.set_title("Comparaison des modeles")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return _save(fig, path, dpi=dpi)


# ----------------------------------------------------------------------- report
def _markdown_table(frame: pd.DataFrame, columns: list[str], float_format: str = "{:.4f}") -> str:
    integer_columns = {"support", "n_samples", "n_normal", "n_attack", "n_features"}
    header = "| " + " | ".join(columns) + " |\n"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |\n"
    lines = []
    for _, row in frame[columns].iterrows():
        cells = []
        for column in columns:
            value = row[column]
            if column in integer_columns and pd.notna(value):
                cells.append(str(int(value)))
            elif isinstance(value, (float, np.floating)):
                cells.append(float_format.format(value))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return header + separator + "\n".join(lines) + "\n"


def write_model_report(
    comparison: pd.DataFrame,
    per_class: pd.DataFrame,
    operating_point: dict[str, Any],
    best_name: str,
    dataset_origin: str,
    path: Path,
) -> Path:
    lines = [
        "# Rapport de modelisation et d'evaluation - AASR-IDS",
        "",
        f"**Origine des donnees** : `{dataset_origin}`",
        "",
        "> Les metriques de test sont mesurees une seule fois, apres selection des",
        "> hyperparametres par validation croisee sur le train.",
        "",
        "## 1. Comparaison des modeles",
        "",
        _markdown_table(
            comparison,
            [
                column
                for column in (
                    "model",
                    "cv_f1_macro_mean",
                    "cv_f1_macro_std",
                    "val_f1_macro",
                    "test_f1_macro",
                    "test_pr_auc_macro",
                    "test_binary_fpr",
                    "test_binary_recall",
                    "train_seconds",
                    "ms_per_flow",
                )
                if column in comparison.columns
            ],
        ),
        "",
        "## 2. Metriques par famille (modele retenu)",
        "",
        f"Modele : **{best_name}**",
        "",
        _markdown_table(
            per_class,
            ["family", "precision", "recall", "f1", "support", "fpr", "fnr", "pr_auc"],
        ),
        "",
        "## 3. Point de fonctionnement",
        "",
        f"- Regle : `{operating_point.get('rule')}`",
        f"- Seuil : **{float(operating_point.get('threshold', float('nan'))):.3f}**",
        f"- FPR : **{float(operating_point.get('fpr', float('nan'))):.4f}**",
        f"- Rappel d'attaque : **{float(operating_point.get('recall', float('nan'))):.4f}**",
        f"- Fausses alertes / million de flux normaux : "
        f"**{float(operating_point.get('alerts_per_million', float('nan'))):.1f}**",
        "",
        "## 4. Figures",
        "",
        "- `reports/figures/09_confusion_matrix.png`",
        "- `reports/figures/10_pr_curves.png`",
        "- `reports/figures/11_threshold_tradeoff.png`",
        "- `reports/figures/12_model_comparison.png`",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Rapport de modelisation ecrit : %s", path)
    return path


# ----------------------------------------------------------------------- saving
def save_evaluation_outputs(
    cfg: Config,
    comparison: pd.DataFrame,
    per_class: pd.DataFrame,
    threshold: pd.DataFrame,
    operating_point: dict[str, Any],
    best_name: str,
    y_true: np.ndarray,
    proba: np.ndarray,
    class_names: list[str],
    matrix: np.ndarray,
    dataset_origin: str,
) -> dict[str, Path]:
    """Ecrit tableaux, figures, predictions et rapport de l'etape 5."""
    tables = cfg.paths["tables"]
    figures = cfg.paths["figures"]
    processed = cfg.paths["processed"]
    models_dir = cfg.paths["models"]
    tables.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    dpi = int(cfg.get("eda.figure_dpi", 150))

    comparison_path = tables / "model_comparison.csv"
    per_class_path = tables / f"per_class_metrics_{best_name}.csv"
    threshold_path = tables / f"threshold_analysis_{best_name}.csv"
    predictions_path = processed / "test_predictions.parquet"
    report_path = models_dir / "model_report.md"

    comparison.to_csv(comparison_path, index=False)
    per_class.to_csv(per_class_path, index=False)
    threshold.to_csv(threshold_path, index=False)

    predictions = pd.DataFrame(
        {
            "y_true": y_true,
            "y_pred": proba.argmax(axis=1),
        }
    )
    for index, name in enumerate(class_names):
        predictions[f"p_{name}"] = proba[:, index]
    predictions.to_parquet(predictions_path, index=False, compression="zstd")

    plot_confusion(matrix, class_names, figures / "09_confusion_matrix.png", dpi=dpi)
    plot_pr_curves(y_true, proba, class_names, figures / "10_pr_curves.png", dpi=dpi)
    plot_threshold_tradeoff(
        threshold, operating_point, figures / "11_threshold_tradeoff.png", dpi=dpi
    )
    plot_model_comparison(comparison, figures / "12_model_comparison.png", dpi=dpi)
    write_model_report(
        comparison, per_class, operating_point, best_name, dataset_origin, report_path
    )

    return {
        "comparison": comparison_path,
        "per_class": per_class_path,
        "threshold": threshold_path,
        "predictions": predictions_path,
        "report": report_path,
    }
