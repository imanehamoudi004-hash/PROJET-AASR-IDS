"""Entrainement et comparaison des modeles (etapes 4-5).

Trois algorithmes sont compares :
- regression logistique : reference interpretable et rapide ;
- Random Forest : non lineaire, robuste, peu de reglage ;
- LightGBM : meilleur compromis performance / latence sur donnees tabulaires.

Protocole
---------
1. Recherche d'hyperparametres par ``RandomizedSearchCV`` sur un sous-echantillon
   stratifie du train (plafond configurable).
2. Reentrainement du meilleur jeu d'hyperparametres sur **tout** le train.
3. Evaluation sur la validation pour departager les modeles.
4. Le test n'est lu qu'une seule fois, a la fin, par ``evaluate_test_models``.
5. Les modeles, le meilleur modele et les metadonnees sont sauvegardes pour le
   deploiement (etape 7).
"""

from __future__ import annotations

import logging
import time
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
)

from ids.config import Config
from ids.models.evaluate import (
    align_probabilities,
    choose_operating_point,
    compute_metrics,
    measure_end_to_end,
    measure_inference,
    save_evaluation_outputs,
    threshold_table,
)
from ids.utils import save_json, stratified_subsample_indices, to_jsonable

LOGGER = logging.getLogger(__name__)

MODEL_LABELS = {
    "logistic_regression": "Regression logistique",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
}


# ------------------------------------------------------------------- estimators
def build_estimator(name: str, cfg: Config, n_classes: int, seed: int) -> Any:
    """Construit un estimateur vierge pour le modele demande."""
    n_jobs = int(cfg.get("models.n_jobs", -1))
    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=seed,
            n_jobs=None,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=n_jobs,
        )
    if name == "lightgbm":
        return LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            class_weight="balanced",
            random_state=seed,
            n_jobs=n_jobs,
            verbosity=-1,
        )
    raise ValueError(f"Modele inconnu : {name!r}")


def enabled_models(cfg: Config) -> list[str]:
    names = []
    for name in MODEL_LABELS:
        if cfg.get(f"models.candidates.{name}.enabled", True):
            names.append(name)
    if not names:
        raise ValueError("Aucun modele active dans models.candidates.")
    return names


def param_grid(cfg: Config, name: str) -> dict[str, list[Any]]:
    grid = cfg.get(f"models.candidates.{name}.param_grid", {}) or {}
    return {key: list(value) if isinstance(value, (list, tuple)) else [value] for key, value in grid.items()}


def _grid_size(grid: dict[str, list[Any]]) -> int:
    size = 1
    for values in grid.values():
        size *= max(1, len(values))
    return size


def make_cv_splitter(
    y: np.ndarray,
    groups: np.ndarray | None,
    cfg: Config,
) -> tuple[Any, int]:
    """StratifiedGroupKFold si des groupes existent, sinon StratifiedKFold."""
    requested = int(cfg.get("models.cv_folds", 5))
    counts = pd.Series(y).value_counts()
    n_splits = max(2, min(requested, int(counts.min())))
    if len(counts) < 2 or int(counts.min()) < 2:
        raise ValueError(
            "Validation croisee impossible : au moins deux exemplaires par classe sont requis."
        )
    seed = int(cfg.get("models.random_state", cfg.get("project.random_state", 42)))
    if groups is not None and len(pd.unique(groups)) >= n_splits:
        return (
            StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed),
            n_splits,
        )
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed), n_splits


# -------------------------------------------------------------------- training
def run_model_comparison(
    cfg: Config,
    train: pd.DataFrame,
    features: list[str],
    class_names: list[str],
    val: pd.DataFrame | None = None,
    dataset_origin: str = "unknown",
) -> dict[str, Any]:
    """Entraine, regle et compare les modeles actives. Le test n'est pas lu."""
    seed = int(cfg.get("models.random_state", cfg.get("project.random_state", 42)))
    n_classes = len(class_names)
    normal_id = 0

    X_full = train[features].to_numpy(dtype=np.float32)
    y_full = train["label_id"].to_numpy(dtype=int)
    group_col = cfg.get("split.group_column", "capture_day")
    groups_full = (
        train[group_col].astype(str).to_numpy()
        if cfg.get("split.strategy") == "group" and group_col in train.columns
        else None
    )

    max_rows = cfg.get("models.max_train_rows", 200000)
    tune_idx = stratified_subsample_indices(y_full, int(max_rows), seed)
    X_tune = X_full[tune_idx]
    y_tune = y_full[tune_idx]
    groups_tune = groups_full[tune_idx] if groups_full is not None else None
    splitter, n_splits = make_cv_splitter(y_tune, groups_tune, cfg)

    artifacts = cfg.paths["artifacts"]
    model_dir = artifacts / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    selection_metric = cfg.get("models.selection_metric", "f1_macro")
    search_iter = int(cfg.get("models.search_iter", 6))
    n_jobs = int(cfg.get("models.n_jobs", -1))

    estimators: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    cv_frames: list[pd.DataFrame] = []

    for name in enabled_models(cfg):
        LOGGER.info("Entrainement %s", MODEL_LABELS.get(name, name))
        estimator = build_estimator(name, cfg, n_classes, seed)
        grid = param_grid(cfg, name)
        n_iter = min(search_iter, _grid_size(grid))
        search = RandomizedSearchCV(
            estimator,
            param_distributions=grid,
            n_iter=max(1, n_iter),
            scoring=selection_metric,
            cv=splitter,
            n_jobs=n_jobs,
            random_state=seed,
            refit=True,
            error_score="raise",
            verbose=0,
        )
        search_start = time.perf_counter()
        search.fit(X_tune, y_tune, groups=groups_tune)
        search_seconds = time.perf_counter() - search_start

        refit_start = time.perf_counter()
        final = clone(search.best_estimator_)
        final.fit(X_full, y_full)
        refit_seconds = time.perf_counter() - refit_start

        estimators[name] = final
        joblib.dump(final, model_dir / f"{name}.joblib")

        record: dict[str, Any] = {
            "model": name,
            "label": MODEL_LABELS.get(name, name),
            "best_params": search.best_params_,
            "cv_f1_macro_mean": float(search.best_score_),
            "cv_f1_macro_std": float(
                search.cv_results_["std_test_score"][search.best_index_]
            ),
            "n_splits": int(n_splits),
            "n_train_tune": int(len(y_tune)),
            "n_train_final": int(len(y_full)),
            "search_seconds": search_seconds,
            "refit_seconds": refit_seconds,
        }

        if val is not None and len(val) > 0:
            X_val = val[features].to_numpy(dtype=np.float32)
            y_val = val["label_id"].to_numpy(dtype=int)
            proba_val = align_probabilities(final, X_val, n_classes)
            pred_val = proba_val.argmax(axis=1)
            metrics = compute_metrics(y_val, pred_val, proba_val, class_names, normal_id)
            record.update(
                {
                    "val_f1_macro": metrics["f1_macro"],
                    "val_f1_weighted": metrics["f1_weighted"],
                    "val_pr_auc_macro": metrics["pr_auc_macro"],
                    "val_binary_fpr": metrics["binary_fpr"],
                    "val_binary_recall": metrics["binary_recall"],
                }
            )
            LOGGER.info(
                "  %s : CV F1=%.4f, val F1=%.4f, val FPR=%.4f",
                name,
                record["cv_f1_macro_mean"],
                record["val_f1_macro"],
                record["val_binary_fpr"],
            )
        else:
            LOGGER.info("  %s : CV F1=%.4f", name, record["cv_f1_macro_mean"])

        cv_frame = pd.DataFrame(search.cv_results_)
        cv_frame.insert(0, "model", name)
        cv_frames.append(cv_frame)
        rows.append(record)

    comparison = pd.DataFrame(rows)
    if "val_f1_macro" in comparison.columns and comparison["val_f1_macro"].notna().any():
        best_name = str(comparison.sort_values("val_f1_macro", ascending=False).iloc[0]["model"])
    else:
        best_name = str(comparison.sort_values("cv_f1_macro_mean", ascending=False).iloc[0]["model"])
    best_estimator = estimators[best_name]

    artifacts.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_estimator, artifacts / "model.joblib")
    save_json(
        {
            "best_model": best_name,
            "label": MODEL_LABELS.get(best_name, best_name),
            "models": {
                row["model"]: {
                    "label": row["label"],
                    "best_params": row["best_params"],
                    "cv_f1_macro_mean": row["cv_f1_macro_mean"],
                    "cv_f1_macro_std": row["cv_f1_macro_std"],
                }
                for row in rows
            },
            "classes": class_names,
            "n_classes": n_classes,
            "features": features,
            "normal_class_id": normal_id,
            "dataset_origin": dataset_origin,
            "selection_metric": selection_metric,
            "cv_folds": n_splits,
            "n_train_tune": int(len(y_tune)),
            "n_train_final": int(len(y_full)),
            "random_state": seed,
        },
        artifacts / "best_params.json",
    )

    tables = cfg.paths["tables"]
    tables.mkdir(parents=True, exist_ok=True)
    comparison_for_csv = comparison.copy()
    comparison_for_csv["best_params"] = comparison_for_csv["best_params"].apply(
        lambda value: str(to_jsonable(value))
    )
    comparison_for_csv.to_csv(tables / "model_training.csv", index=False)
    pd.concat(cv_frames, ignore_index=True).to_csv(tables / "model_cv_results.csv", index=False)

    LOGGER.info(
        "Comparaison terminee : meilleur modele = %s (val F1=%.4f)",
        best_name,
        float(comparison.loc[comparison["model"] == best_name, "val_f1_macro"].iloc[0])
        if "val_f1_macro" in comparison.columns
        else float("nan"),
    )
    return {
        "models": estimators,
        "best_name": best_name,
        "best_estimator": best_estimator,
        "comparison": comparison,
        "cv_results": pd.concat(cv_frames, ignore_index=True),
        "n_splits": n_splits,
    }


# -------------------------------------------------------------------- testing
def evaluate_test_models(
    cfg: Config,
    models: dict[str, Any],
    test: pd.DataFrame,
    features: list[str],
    all_features: list[str],
    class_names: list[str],
    comparison: pd.DataFrame,
    best_name: str,
    normal_id: int = 0,
    preprocessor: Any | None = None,
    raw_test: pd.DataFrame | None = None,
    dataset_origin: str = "unknown",
) -> dict[str, Any]:
    """Evalue les modeles sur le test (une seule fois) et ecrit les artefacts."""
    if test is None or len(test) == 0:
        raise ValueError("Split de test vide : impossible d'evaluer les modeles.")

    X_test = test[features].to_numpy(dtype=np.float32)
    y_test = test["label_id"].to_numpy(dtype=int)
    batch_size = int(cfg.get("evaluation.inference_batch_size", 1024))
    rows: list[dict[str, Any]] = []
    all_metrics: dict[str, dict[str, Any]] = {}
    all_probas: dict[str, np.ndarray] = {}

    for name, model in models.items():
        LOGGER.info("Evaluation test : %s", MODEL_LABELS.get(name, name))
        proba = align_probabilities(model, X_test, len(class_names))
        pred = proba.argmax(axis=1)
        metrics = compute_metrics(y_test, pred, proba, class_names, normal_id)
        timing = measure_inference(model, X_test, batch_size=batch_size)
        end_to_end = None
        if preprocessor is not None and raw_test is not None and len(raw_test) == len(test):
            end_to_end = measure_end_to_end(
                preprocessor,
                model,
                raw_test,
                all_features,
                features,
                batch_size=batch_size,
            )
        row = {
            "model": name,
            "test_f1_macro": metrics["f1_macro"],
            "test_f1_weighted": metrics["f1_weighted"],
            "test_precision_macro": metrics["precision_macro"],
            "test_recall_macro": metrics["recall_macro"],
            "test_accuracy": metrics["accuracy"],
            "test_pr_auc_macro": metrics["pr_auc_macro"],
            "test_roc_auc_macro": metrics["roc_auc_macro"],
            "test_binary_fpr": metrics["binary_fpr"],
            "test_binary_recall": metrics["binary_recall"],
            "test_alerts_per_million": metrics["alerts_per_million"],
            "ms_per_flow": timing["ms_per_flow"],
            "flows_per_second": timing["flows_per_second"],
            "e2e_ms_per_flow": end_to_end["ms_per_flow"] if end_to_end else float("nan"),
        }
        rows.append(row)
        all_metrics[name] = metrics
        all_probas[name] = proba

    tested = pd.DataFrame(rows)
    if "model" in comparison.columns:
        merged = comparison.merge(tested, on="model", how="left")
    else:
        merged = tested
    merged = merged.sort_values("test_f1_macro", ascending=False).reset_index(drop=True)

    best_metrics = all_metrics[best_name]
    best_proba = all_probas[best_name]
    threshold = threshold_table(best_metrics["y_binary"], best_metrics["p_attack"])
    operating_point = choose_operating_point(threshold, cfg)

    paths = save_evaluation_outputs(
        cfg,
        merged,
        best_metrics["per_class"],
        threshold,
        operating_point,
        best_name,
        y_test,
        best_proba,
        class_names,
        best_metrics["confusion_matrix"],
        dataset_origin,
    )

    # Trace des versions pour la reproductibilite.
    packages = {}
    for package in ("scikit-learn", "lightgbm", "pandas", "numpy", "imbalanced-learn"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:  # pragma: no cover
            packages[package] = "absent"
    summary = {
        "dataset_origin": dataset_origin,
        "best_model": best_name,
        "best_metrics": {
            key: value
            for key, value in best_metrics.items()
            if key not in {"confusion_matrix", "per_class", "y_binary", "p_attack"}
        },
        "operating_point": operating_point,
        "versions": packages,
        "paths": {key: str(value) for key, value in paths.items()},
    }
    save_json(summary, cfg.paths["models"] / "evaluation_summary.json")

    LOGGER.info(
        "Test %s : F1 macro=%.4f, PR-AUC=%.4f, FPR=%.4f, %.3f ms/flux",
        best_name,
        best_metrics["f1_macro"],
        best_metrics["pr_auc_macro"],
        best_metrics["binary_fpr"],
        float(merged.loc[merged["model"] == best_name, "ms_per_flow"].iloc[0]),
    )
    return {
        "comparison": merged,
        "best_name": best_name,
        "best_metrics": best_metrics,
        "threshold": threshold,
        "operating_point": operating_point,
        "paths": paths,
        "summary": summary,
    }
