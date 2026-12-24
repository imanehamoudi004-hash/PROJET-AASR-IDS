"""Explicabilite globale et locale par SHAP (etape 6).

Le modele retenu est un modele d'arbres (LightGBM ou Random Forest) : on utilise
``shap.TreeExplainer``, exact et rapide sur ce type de modele. Pour une
regression logistique, ``shap.LinearExplainer`` est employe a la place.

Sorties
-------
- ``reports/tables/shap_global.csv`` : importance moyenne |SHAP| par variable ;
- ``reports/tables/shap_by_class.csv`` : importance par famille ;
- ``reports/tables/shap_local_cases.csv`` : contributions des cas FP/FN ;
- ``reports/figures/14_shap_global.png`` et ``15_shap_by_class.png``.

Les valeurs SHAP sont calculees sur un echantillon stratifie du **test**, jamais
sur le train : on explique le comportement en generalisation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import shap  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from ids.config import Config  # noqa: E402
from ids.utils import load_json, save_json, stratified_subsample_indices  # noqa: E402

LOGGER = logging.getLogger(__name__)


# ------------------------------------------------------------------- donnees
def _load_model_and_data(
    cfg: Config,
) -> tuple[Any, pd.DataFrame, list[str], list[str], dict[str, Any]]:
    params_path = cfg.paths["artifacts"] / "best_params.json"
    model_path = cfg.paths["artifacts"] / "model.joblib"
    test_path = cfg.paths["processed"] / "test.parquet"
    for path in (params_path, model_path, test_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Artefact manquant : {path}. Lancez scripts/run_models.py avant l'etape 6."
            )
    params = load_json(params_path)
    model = joblib.load(model_path)
    test = pd.read_parquet(test_path)
    features = [feature for feature in params["features"] if feature in test.columns]
    classes = list(params["classes"])
    if not features:
        raise ValueError("Aucune variable du modele n'est presente dans le split de test.")
    return model, test, features, classes, params


# ------------------------------------------------------------------ shap core
def _to_3d(values: Any, n_samples: int, n_features: int, n_classes: int) -> np.ndarray:
    """Normalise la sortie SHAP en tableau (lignes, variables, classes)."""
    if isinstance(values, list):
        stacked = np.stack([np.asarray(item, dtype=np.float64) for item in values], axis=-1)
    else:
        stacked = np.asarray(values, dtype=np.float64)
    if stacked.ndim == 2:
        stacked = stacked[:, :, None]
    if stacked.ndim != 3:
        raise ValueError(f"Sortie SHAP inattendue : forme {stacked.shape}")
    if stacked.shape[2] == 1 and n_classes > 1:
        stacked = np.repeat(stacked, n_classes, axis=2)
    if stacked.shape[:2] != (n_samples, n_features):
        raise ValueError(
            f"Sortie SHAP incompatible : {stacked.shape} au lieu de "
            f"({n_samples}, {n_features}, {n_classes})"
        )
    return stacked


def build_explainer(model: Any, background: np.ndarray) -> Any:
    """Choisit l'explainer adapte au type de modele."""
    if isinstance(model, LogisticRegression):
        masker = shap.maskers.Independent(background, max_samples=min(200, len(background)))
        return shap.LinearExplainer(model, masker)
    try:
        return shap.TreeExplainer(model)
    except Exception as exc:  # pragma: no cover - depend du modele
        LOGGER.warning("TreeExplainer indisponible (%s), repli sur KernelExplainer.", exc)
        return shap.KernelExplainer(model.predict_proba, background[: min(100, len(background))])


def explain_matrix(explainer: Any, X: np.ndarray, n_classes: int) -> np.ndarray:
    """Calcule les valeurs SHAP et les normalise en (n, variables, classes)."""
    try:
        raw = explainer.shap_values(X)
    except Exception:  # pragma: no cover - anciennes versions / modeles exotiques
        raw = explainer(X).values
    return _to_3d(raw, X.shape[0], X.shape[1], n_classes)


# --------------------------------------------------------------------- figures
def _save(fig: plt.Figure, path: Path, dpi: int = 150) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    LOGGER.info("Figure enregistree : %s", path.name)
    return path


def plot_global_importance(
    importance: pd.DataFrame,
    path: Path,
    top_n: int = 25,
    dpi: int = 150,
) -> Path:
    frame = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.3 * len(frame))))
    ax.barh(frame["feature"], frame["mean_abs_shap"], color="#1565c0", alpha=0.85)
    ax.set_xlabel("Importance moyenne |SHAP| (classes moyennees)")
    ax.set_title("Variables les plus influentes (SHAP, echantillon de test)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return _save(fig, path, dpi=dpi)


def plot_class_importance(
    by_class: pd.DataFrame,
    classes: list[str],
    path: Path,
    top_n: int = 15,
    dpi: int = 150,
) -> Path:
    top_features = by_class.sort_values("mean_abs_shap", ascending=False).head(top_n)["feature"]
    matrix = (
        by_class.set_index("feature")
        .loc[top_features, classes]
        .astype(float)
    )
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(classes)), max(5, 0.35 * len(matrix))))
    sns.heatmap(matrix, cmap="viridis", ax=ax, cbar_kws={"label": "|SHAP| moyen"})
    ax.set_xlabel("Famille")
    ax.set_ylabel("Variable")
    ax.set_title("Importance SHAP par famille (top variables globales)")
    fig.tight_layout()
    return _save(fig, path, dpi=dpi)


# ------------------------------------------------------------------------ local
def local_case_contributions(
    explainer: Any,
    test: pd.DataFrame,
    features: list[str],
    classes: list[str],
    cases: pd.DataFrame,
    n_classes: int,
    top_k: int = 5,
) -> pd.DataFrame:
    """Contributions SHAP des variables pour les cas FP/FN selectionnes."""
    if cases.empty:
        return pd.DataFrame(
            columns=[
                "index",
                "case_type",
                "true_family",
                "predicted_family",
                "feature",
                "shap_value",
                "feature_value",
            ]
        )
    indices = [int(value) for value in cases["index"] if 0 <= int(value) < len(test)]
    if not indices:
        return pd.DataFrame()
    X_cases = test.iloc[indices][features].to_numpy(dtype=np.float32)
    values = explain_matrix(explainer, X_cases, n_classes)
    rows: list[dict[str, Any]] = []
    for position, index in enumerate(indices):
        case = cases.loc[cases["index"] == index].iloc[0]
        predicted_id = (
            classes.index(case["predicted_family"])
            if case["predicted_family"] in classes
            else int(values.shape[2] - 1)
        )
        contributions = values[position, :, predicted_id]
        order = np.argsort(np.abs(contributions))[::-1][:top_k]
        for feature_index in order:
            rows.append(
                {
                    "index": index,
                    "case_type": case["case_type"],
                    "true_family": case["true_family"],
                    "predicted_family": case["predicted_family"],
                    "feature": features[feature_index],
                    "shap_value": float(contributions[feature_index]),
                    "feature_value": float(X_cases[position, feature_index]),
                }
            )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------ main
def run_shap_analysis(cfg: Config) -> dict[str, Any]:
    """Calcule les importances SHAP globales, par classe et pour les cas d'erreur."""
    model, test, features, classes, params = _load_model_and_data(cfg)
    seed = int(cfg.get("project.random_state", 42))
    max_rows = int(cfg.get("evaluation.shap_sample_rows", 2000))
    y = test["label_id"].to_numpy(dtype=int)
    sample = stratified_subsample_indices(y, max_rows, seed)
    X = test.iloc[sample][features].to_numpy(dtype=np.float32)

    LOGGER.info("SHAP sur %d flux de test et %d variables", len(X), len(features))
    explainer = build_explainer(model, X[: min(200, len(X))])
    values = explain_matrix(explainer, X, len(classes))

    absolute = np.abs(values)
    global_importance = absolute.mean(axis=(0, 2))
    by_class_values = absolute.mean(axis=0)

    global_frame = pd.DataFrame(
        {"feature": features, "mean_abs_shap": global_importance}
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    global_frame["rank"] = np.arange(1, len(global_frame) + 1)

    by_class = pd.DataFrame({"feature": features, "mean_abs_shap": global_importance})
    for index, name in enumerate(classes):
        by_class[name] = by_class_values[:, index]
    by_class = by_class.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    tables = cfg.paths["tables"]
    figures = cfg.paths["figures"]
    tables.mkdir(parents=True, exist_ok=True)
    global_frame.to_csv(tables / "shap_global.csv", index=False)
    by_class.to_csv(tables / "shap_by_class.csv", index=False)

    cases_path = tables / "error_cases.csv"
    cases = pd.read_csv(cases_path) if cases_path.exists() else pd.DataFrame()
    local = local_case_contributions(
        explainer, test, features, classes, cases, len(classes)
    )
    local.to_csv(tables / "shap_local_cases.csv", index=False)

    dpi = int(cfg.get("eda.figure_dpi", 150))
    plot_global_importance(
        global_frame, figures / "14_shap_global.png", top_n=25, dpi=dpi
    )
    plot_class_importance(
        by_class, classes, figures / "15_shap_by_class.png", top_n=15, dpi=dpi
    )

    summary = {
        "dataset_origin": params.get("dataset_origin", "unknown"),
        "best_model": params.get("best_model"),
        "n_samples": int(len(X)),
        "n_features": len(features),
        "n_classes": len(classes),
        "top_features": global_frame.head(15)[["feature", "mean_abs_shap"]].to_dict(
            orient="records"
        ),
        "n_local_cases": int(len(local)),
        "paths": {
            "global": str(tables / "shap_global.csv"),
            "by_class": str(tables / "shap_by_class.csv"),
            "local_cases": str(tables / "shap_local_cases.csv"),
            "global_figure": str(figures / "14_shap_global.png"),
            "class_figure": str(figures / "15_shap_by_class.png"),
        },
    }
    save_json(summary, cfg.paths["models"] / "shap_summary.json")
    LOGGER.info(
        "SHAP termine : variables dominantes = %s",
        ", ".join(global_frame.head(5)["feature"]),
    )
    return {
        "global": global_frame,
        "by_class": by_class,
        "local_cases": local,
        "summary": summary,
        "paths": summary["paths"],
    }
