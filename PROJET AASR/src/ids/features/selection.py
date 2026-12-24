"""Selection de variables : variance, correlation, information mutuelle, RF.

Objectifs
---------
1. Retirer les variables quasi constantes et les redondances fortes, qui
   n'apportent pas d'information et augmentent le cout d'inference.
2. Classer les variables restantes avec trois points de vue complementaires :
   - information mutuelle : dependances non lineaires, sans hypothese de forme ;
   - importance Random Forest : interactions et frontieres non lineaires ;
   - ANOVA F : reference lineaire rapide.
3. Choisir un nombre de variables par **compromis performance / parcimonie**,
   mesure par validation croisee sur le train uniquement.
4. Mesurer la part d'artefact du banc d'essai par **ablation** des variables
   sensibles (Destination Port, fenetres TCP initiales).

Regles anti-fuite
-----------------
- Toute la selection est ajustee sur le train ; le test n'est jamais lu ici.
- La performance de la courbe est estimee par validation croisee *dans* le
  train, jamais sur le test.
- Les variables sont evaluees sur les donnees deja pretraitees, c'est-a-dire
  exactement ce que verront les modeles de l'etape 4.
"""

from __future__ import annotations

import logging
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # compatible serveur / CI

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.feature_selection import f_classif, mutual_info_classif  # noqa: E402
from sklearn.model_selection import (  # noqa: E402
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
)

from ids.config import Config  # noqa: E402
from ids.utils import save_json, stratified_subsample_indices  # noqa: E402

LOGGER = logging.getLogger(__name__)

SCORE_COLUMNS = ["mutual_information", "rf_importance", "anova_f"]
METHOD_LABELS = {
    "mutual_information": "Information mutuelle",
    "rf_importance": "Importance Random Forest",
    "anova_f": "ANOVA F",
}


# --------------------------------------------------------------------------- utils
def _as_matrix(frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    values = frame[features].to_numpy(dtype=np.float64)
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def _stratified_subsample(
    y: np.ndarray | pd.Series,
    max_rows: int | None,
    seed: int,
) -> np.ndarray:
    """Sous-echantillon stratifie (implementation partagee dans ids.utils)."""
    return stratified_subsample_indices(y, max_rows, seed)


def _finite(values: np.ndarray | pd.Series) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(array), array, 0.0)


# --------------------------------------------------------------------- scoring
def score_features(
    frame: pd.DataFrame,
    features: list[str],
    cfg: Config,
    label_col: str = "label_id",
) -> pd.DataFrame:
    """Calcule variance, information mutuelle, importance RF et ANOVA F."""
    seed = int(cfg.get("project.random_state", 42))
    y = frame[label_col].to_numpy()
    X = _as_matrix(frame, features)

    mi_rows = int(cfg.get("selection.mi_sample_rows", 20000))
    mi_idx = _stratified_subsample(y, mi_rows, seed)
    LOGGER.info(
        "Information mutuelle sur %d lignes, %d variables", len(mi_idx), len(features)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UserWarning)
        mi = mutual_info_classif(
            X[mi_idx],
            y[mi_idx],
            discrete_features=False,
            random_state=seed,
            n_neighbors=3,
        )
        anova, _ = f_classif(X[mi_idx], y[mi_idx])

    rf_rows = int(cfg.get("selection.rf_max_samples", 60000))
    rf_idx = _stratified_subsample(y, rf_rows, seed)
    LOGGER.info(
        "Importance Random Forest sur %d lignes (%d arbres)",
        len(rf_idx),
        int(cfg.get("selection.rf_estimators", 200)),
    )
    forest = RandomForestClassifier(
        n_estimators=int(cfg.get("selection.rf_estimators", 200)),
        max_depth=cfg.get("selection.rf_max_depth"),
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=int(cfg.get("models.n_jobs", -1)),
    )
    forest.fit(X[rf_idx], y[rf_idx])

    return pd.DataFrame(
        {
            "feature": features,
            "variance": _finite(np.var(X, axis=0)),
            "mutual_information": _finite(mi),
            "rf_importance": _finite(forest.feature_importances_),
            "anova_f": _finite(anova),
        }
    )


def add_composite_score(
    scores: pd.DataFrame,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Ajoute un score composite (moyenne des rangs percentiles).

    Chaque methode est ramenee a un rang percentile, puis moyennee. Cela evite
    qu'une echelle (ANOVA F, par exemple) ecrase les autres.
    """
    scored = scores.copy()
    if features is not None:
        mask = scored["feature"].isin(features)
    else:
        mask = pd.Series(True, index=scored.index)

    ranks = pd.DataFrame(index=scored.index)
    for column in SCORE_COLUMNS:
        values = scored.loc[mask, column].astype(float)
        ranks[column] = np.nan
        if len(values) and values.nunique() > 1:
            ranks.loc[mask, column] = values.rank(pct=True, method="average")
        elif len(values):
            ranks.loc[mask, column] = 0.5

    scored["composite_score"] = ranks.mean(axis=1, skipna=True)
    if features is not None:
        scored.loc[~mask, "composite_score"] = np.nan
    scored["composite_rank"] = scored["composite_score"].rank(
        ascending=False, method="first"
    )
    return scored


# -------------------------------------------------------------------- filtering
def variance_filter(
    X: np.ndarray,
    features: list[str],
    threshold: float = 0.0,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Retire les variables de variance <= seuil (constantes par defaut)."""
    variances = np.var(X, axis=0)
    kept: list[str] = []
    dropped: list[dict[str, Any]] = []
    for feature, variance in zip(features, variances, strict=False):
        if variance > threshold:
            kept.append(feature)
        else:
            dropped.append({"feature": feature, "variance": float(variance)})
    return kept, dropped


def correlation_filter(
    X: np.ndarray,
    features: list[str],
    threshold: float = 0.98,
    priority: dict[str, float] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Retire un membre de chaque paire dont |rho| depasse le seuil.

    ``priority`` (score composite) tranche : la variable la mieux classee est
    conservee. A score egal, la variable la plus a gauche dans la liste est
    conservee, ce qui rend le resultat deterministe.
    """
    if len(features) < 2:
        return list(features), []

    priority = priority or {}
    frame = pd.DataFrame(X, columns=features)
    correlation = frame.corr(method="spearman").abs()

    pairs: list[tuple[float, str, str]] = []
    for i, feature_a in enumerate(features):
        for feature_b in features[i + 1 :]:
            value = correlation.at[feature_a, feature_b]
            if np.isfinite(value) and value >= threshold:
                pairs.append((float(value), feature_a, feature_b))
    pairs.sort(key=lambda item: item[0], reverse=True)

    kept = set(features)
    dropped: list[dict[str, Any]] = []
    for value, feature_a, feature_b in pairs:
        if feature_a not in kept or feature_b not in kept:
            continue
        score_a = float(priority.get(feature_a, 0.0))
        score_b = float(priority.get(feature_b, 0.0))
        if score_a >= score_b:
            winner, loser = feature_a, feature_b
        else:
            winner, loser = feature_b, feature_a
        kept.discard(loser)
        dropped.append(
            {
                "feature_a": feature_a,
                "feature_b": feature_b,
                "correlation": value,
                "kept": winner,
                "dropped": loser,
                "priority_kept": priority.get(winner, 0.0),
                "priority_dropped": priority.get(loser, 0.0),
            }
        )

    return [feature for feature in features if feature in kept], dropped


# ------------------------------------------------------------------ evaluation
def _make_splitter(
    y: np.ndarray,
    groups: np.ndarray | None,
    cfg: Config,
) -> tuple[Any | None, int]:
    requested = int(cfg.get("selection.cv_folds", 3))
    counts = pd.Series(y).value_counts()
    if len(counts) < 2 or int(counts.min()) < 2:
        return None, 0
    n_splits = max(2, min(requested, int(counts.min())))
    seed = int(cfg.get("project.random_state", 42))

    if groups is not None:
        n_groups = len(pd.unique(groups))
        if n_groups >= n_splits:
            try:
                return (
                    StratifiedGroupKFold(
                        n_splits=n_splits, shuffle=True, random_state=seed
                    ),
                    n_splits,
                )
            except ValueError as exc:  # pragma: no cover - depend de la version sklearn
                LOGGER.warning("StratifiedGroupKFold indisponible : %s", exc)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed), n_splits


def evaluate_subset(
    frame: pd.DataFrame,
    features: list[str],
    cfg: Config,
    label_col: str = "label_id",
) -> dict[str, Any]:
    """Estime le F1 macro par validation crovee sur le train."""
    start = time.perf_counter()
    if not features:
        return {
            "f1_macro_mean": float("nan"),
            "f1_macro_std": float("nan"),
            "n_splits": 0,
            "seconds": 0.0,
        }

    seed = int(cfg.get("project.random_state", 42))
    y_all = frame[label_col].to_numpy()
    max_rows = int(cfg.get("selection.eval_max_rows", 30000))
    indices = _stratified_subsample(y_all, max_rows, seed)
    subset = frame.iloc[indices]
    y = y_all[indices]
    X = _as_matrix(subset, features)

    groups = None
    group_col = cfg.get("split.group_column", "capture_day")
    if cfg.get("split.strategy") == "group" and group_col in subset.columns:
        groups = subset[group_col].astype(str).to_numpy()

    splitter, n_splits = _make_splitter(y, groups, cfg)
    if splitter is None:
        return {
            "f1_macro_mean": float("nan"),
            "f1_macro_std": float("nan"),
            "n_splits": 0,
            "seconds": time.perf_counter() - start,
        }

    model = RandomForestClassifier(
        n_estimators=int(cfg.get("selection.eval_estimators", 120)),
        max_depth=cfg.get("selection.eval_max_depth", 18),
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=1,  # la parallelisation est assuree par cross_val_score
    )
    try:
        values = cross_val_score(
            model,
            X,
            y,
            cv=splitter,
            groups=groups,
            scoring="f1_macro",
            n_jobs=int(cfg.get("models.n_jobs", -1)),
            error_score=np.nan,
        )
    except ValueError as exc:
        LOGGER.warning("Validation croisee impossible : %s", exc)
        values = np.array([np.nan])

    return {
        "f1_macro_mean": float(np.nanmean(values)) if np.isfinite(values).any() else float("nan"),
        "f1_macro_std": float(np.nanstd(values)) if np.isfinite(values).any() else float("nan"),
        "n_splits": int(n_splits),
        "seconds": time.perf_counter() - start,
    }


def plan_curve_sizes(n_features: int, cfg: Config) -> list[int]:
    """Tailles evaluees : fractions de l'espace + toutes les variables."""
    fractions = cfg.get("selection.curve_fractions", [0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0])
    minimum = int(cfg.get("selection.min_features", 8))
    sizes = {
        max(1, min(n_features, int(round(float(fraction) * n_features))))
        for fraction in fractions
    }
    sizes.add(n_features)
    if n_features >= minimum:
        sizes.add(minimum)
    return sorted(sizes)


def evaluate_curve(
    frame: pd.DataFrame,
    ranked_features: list[str],
    cfg: Config,
    label_col: str = "label_id",
) -> pd.DataFrame:
    """Evalue le F1 macro pour des prefixes de plus en plus grands."""
    rows: list[dict[str, Any]] = []
    for size in plan_curve_sizes(len(ranked_features), cfg):
        subset = ranked_features[:size]
        metrics = evaluate_subset(frame, subset, cfg, label_col=label_col)
        row = {"n_features": size, **metrics}
        rows.append(row)
        LOGGER.info(
            "Courbe : %d variables -> F1 macro %.4f (+/- %.4f)",
            size,
            row["f1_macro_mean"],
            row["f1_macro_std"],
        )
    return pd.DataFrame(rows)


def choose_feature_count(curve: pd.DataFrame, cfg: Config) -> tuple[int, dict[str, Any]]:
    """Choisit le plus petit nombre de variables a moins de ``tolerance`` du best."""
    valid = curve[np.isfinite(curve["f1_macro_mean"])]
    if valid.empty:
        fallback = int(curve["n_features"].max())
        return fallback, {"rule": "fallback_max", "reason": "aucune mesure valide"}

    best_row = valid.loc[valid["f1_macro_mean"].idxmax()]
    best = float(best_row["f1_macro_mean"])
    tolerance = float(cfg.get("selection.parsimony_tolerance", 0.005))
    eligible = valid[valid["f1_macro_mean"] >= best - tolerance]
    chosen = eligible.sort_values("n_features").iloc[0]
    minimum = int(cfg.get("selection.min_features", 8))
    n_chosen = max(minimum, int(chosen["n_features"]))
    if n_chosen > int(valid["n_features"].max()):
        n_chosen = int(valid["n_features"].max())
    return n_chosen, {
        "rule": "plus_petit_dans_la_tolerance",
        "tolerance": tolerance,
        "best_f1_macro": best,
        "best_n_features": int(best_row["n_features"]),
        "chosen_f1_macro": float(chosen["f1_macro_mean"]),
    }


# -------------------------------------------------------------------- ablation
def build_ablation_configs(
    selected: list[str],
    all_features: list[str],
    sensitive: list[str],
) -> dict[str, list[str]]:
    """Construit les configurations d'ablation, sans doublon."""
    destination = [f for f in sensitive if "destination" in f.lower() and "port" in f.lower()]
    init_windows = [f for f in selected if f.lower().startswith("init_win_bytes")]

    candidates = {
        "all_features": list(all_features),
        "ranked_selected": list(selected),
        "selected_no_destination_port": [f for f in selected if f not in destination],
        "selected_no_init_windows": [f for f in selected if f not in init_windows],
        "selected_no_sensitive": [f for f in selected if f not in sensitive],
    }

    unique: dict[str, list[str]] = {}
    seen: set[tuple[str, ...]] = set()
    for name, features in candidates.items():
        key = tuple(features)
        if not features or key in seen:
            continue
        seen.add(key)
        unique[name] = features
    return unique


def run_ablation(
    frame: pd.DataFrame,
    configs: dict[str, list[str]],
    cfg: Config,
    label_col: str = "label_id",
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for name, features in configs.items():
        LOGGER.info("Ablation %s (%d variables)", name, len(features))
        metrics = evaluate_subset(frame, features, cfg, label_col=label_col)
        rows.append({"configuration": name, "n_features": len(features), **metrics})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- outputs
def plot_feature_selection(
    result: dict[str, Any],
    path: Path,
    dpi: int = 150,
    top_n: int = 15,
) -> Path:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    curve = result["curve"]
    scores = result["scores"]
    selected = set(result["selected_features"])

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    ax = axes[0]
    ax.plot(curve["n_features"], curve["f1_macro_mean"], marker="o", color="#1565c0")
    ax.fill_between(
        curve["n_features"],
        curve["f1_macro_mean"] - curve["f1_macro_std"],
        curve["f1_macro_mean"] + curve["f1_macro_std"],
        alpha=0.18,
        color="#1565c0",
    )
    ax.axvline(result["selected_k"], color="#c62828", linestyle="--", linewidth=1.4)
    ax.annotate(
        f"{result['selected_k']} variables",
        xy=(result["selected_k"], ax.get_ylim()[0]),
        xytext=(6, 10),
        textcoords="offset points",
        color="#c62828",
        fontsize=9,
    )
    ax.set_xlabel("Nombre de variables conservees")
    ax.set_ylabel("F1 macro (validation croisee train)")
    ax.set_title("Compromis performance / parcimonie")

    top = scores.sort_values("composite_score", ascending=False).head(top_n)
    ordered = top.iloc[::-1]
    colors = ["#2e7d32" if feature in selected else "#9e9e9e" for feature in ordered["feature"]]
    axes[1].barh(ordered["feature"], ordered["composite_score"], color=colors)
    axes[1].set_xlabel("Score composite (moyenne des rangs)")
    axes[1].set_title(f"Top {len(top)} variables")
    axes[1].tick_params(axis="y", labelsize=8)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    LOGGER.info("Figure enregistree : %s", path.name)
    return path


def _markdown_table(frame: pd.DataFrame, columns: list[str], float_format: str = "{:.4f}") -> str:
    integer_columns = {"n_features", "n_splits", "support", "count"}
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


def write_markdown_report(result: dict[str, Any], path: Path) -> Path:
    summary = result["summary"]
    selected = result["selected_features"]
    curve = result["curve"]
    ablation = result["ablation"]

    curve_table = curve.copy()
    curve_table["n_features"] = curve_table["n_features"].astype(int)
    curve_table["n_splits"] = curve_table["n_splits"].astype(int)
    ablation_table = ablation.copy()
    if not ablation_table.empty:
        ablation_table["n_features"] = ablation_table["n_features"].astype(int)

    lines = [
        "# Rapport de selection de variables - AASR-IDS",
        "",
        f"**Origine des donnees** : `{summary.get('dataset_origin', 'inconnue')}`",
        "",
        f"- Variables en entree : **{summary['n_input_features']}**",
        f"- Retirees par variance : **{summary['variance']['n_dropped']}**",
        f"- Retirees par correlation (> {summary['correlation']['threshold']:.2f}) : "
        f"**{summary['correlation']['n_dropped']}**",
        f"- Variables retenues : **{summary['n_selected']}**",
        f"- Regle de choix : {summary['selection_rule']['rule']} "
        f"(meilleur F1 macro = {summary['selection_rule'].get('best_f1_macro', float('nan')):.4f})",
        "",
        "## 1. Courbe performance / nombre de variables",
        "",
        "![Selection de variables](../figures/07_feature_selection.png)",
        "",
        _markdown_table(
            curve_table,
            ["n_features", "f1_macro_mean", "f1_macro_std", "n_splits"],
        ),
        "",
        "## 2. Variables retenues",
        "",
        ", ".join(f"`{feature}`" for feature in selected),
        "",
        "## 3. Ablation des variables sensibles",
        "",
        _markdown_table(
            ablation_table,
            ["configuration", "n_features", "f1_macro_mean", "f1_macro_std"],
        ),
        "",
        "Lecture : l'ecart entre `all_features` et `selected_no_sensitive` mesure la",
        "part d'artefact du banc d'essai. Un ecart faible signifie que le modele ne",
        "depend pas uniquement des variables identifiantes putatives.",
        "",
        "## 4. Redondances supprimees (extrait)",
        "",
    ]
    dropped = summary["correlation"].get("dropped", [])
    if dropped:
        frame = pd.DataFrame(dropped).head(15)
        lines.append(
            _markdown_table(
                frame,
                ["feature_a", "feature_b", "correlation", "kept", "dropped"],
            )
        )
    else:
        lines.append("_Aucune paire au-dessus du seuil._")
    lines.append("")
    lines.append(
        f"_Rapport genere automatiquement le {datetime.now(timezone.utc).isoformat()}._"
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Rapport de selection ecrit : %s", path)
    return path


def save_selection_outputs(
    cfg: Config,
    result: dict[str, Any],
    dataset_origin: str = "unknown",
) -> dict[str, Path]:
    """Ecrit scores, courbe, ablation, JSON final, figure et rapport."""
    tables = cfg.paths["tables"]
    figures = cfg.paths["figures"]
    artifacts = cfg.paths["artifacts"]
    tables.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)

    scores_path = tables / "feature_selection_scores.csv"
    curve_path = tables / "feature_selection_curve.csv"
    ablation_path = tables / "feature_selection_ablation.csv"
    summary_path = tables / "feature_selection_summary.json"
    selected_path = artifacts / "selected_features.json"
    figure_path = figures / "07_feature_selection.png"
    report_path = cfg.paths["reports"] / "eda" / "feature_selection_report.md"

    result["scores"].to_csv(scores_path, index=False)
    result["curve"].to_csv(curve_path, index=False)
    result["ablation"].to_csv(ablation_path, index=False)

    summary = dict(result["summary"])
    summary["dataset_origin"] = dataset_origin
    summary["created_at"] = datetime.now(timezone.utc).isoformat()
    result["summary"] = summary
    save_json(summary, summary_path)
    save_json(
        {
            "created_at": summary["created_at"],
            "dataset_origin": dataset_origin,
            "n_input_features": summary["n_input_features"],
            "n_selected": summary["n_selected"],
            "selection_rule": summary["selection_rule"],
            "selected_features": result["selected_features"],
            "ranking": summary["ranking"],
            "curve": result["curve"].to_dict(orient="records"),
            "ablation": result["ablation"].to_dict(orient="records"),
        },
        selected_path,
    )
    plot_feature_selection(
        result,
        figure_path,
        dpi=int(cfg.get("eda.figure_dpi", 150)),
        top_n=int(cfg.get("selection.top_k_report", 15)),
    )
    write_markdown_report(result, report_path)

    return {
        "scores": scores_path,
        "curve": curve_path,
        "ablation": ablation_path,
        "summary": summary_path,
        "selected_features": selected_path,
        "figure": figure_path,
        "report": report_path,
    }


# ------------------------------------------------------------------------ main
def run_feature_selection(
    cfg: Config,
    train: pd.DataFrame,
    features: list[str] | None = None,
    label_col: str = "label_id",
) -> dict[str, Any]:
    """Execute la selection complete sur le train et retourne les artefacts.

    Le test n'est jamais consulte : toutes les mesures sont faites sur le train
    par validation croisee.
    """
    start = time.perf_counter()
    seed = int(cfg.get("project.random_state", 42))
    if features is None:
        excluded = {
            label_col,
            "label_family",
            "Label",
            "_row_id",
            "source_file",
            "capture_day",
        }
        features = [column for column in train.columns if column not in excluded]
    features = list(features)
    if len(features) < 2:
        raise ValueError("Au moins deux variables sont necessaires pour la selection.")

    LOGGER.info("Selection de variables sur %d variables candidates", len(features))
    scores = score_features(train, features, cfg, label_col=label_col)
    scores = add_composite_score(scores)
    priority = dict(
        zip(scores["feature"], scores["composite_score"], strict=False)
    )

    X = _as_matrix(train, features)
    variance_threshold = float(cfg.get("selection.variance_threshold", 0.0))
    kept_variance, dropped_variance = variance_filter(X, features, variance_threshold)
    LOGGER.info(
        "Variance > %.6g : %d variables conservees, %d retirees",
        variance_threshold,
        len(kept_variance),
        len(dropped_variance),
    )

    corr_threshold = float(
        cfg.get(
            "selection.correlation_threshold",
            cfg.get("preprocessing.correlation_threshold", 0.98),
        )
    )
    kept_corr, dropped_corr = correlation_filter(
        _as_matrix(train, kept_variance),
        kept_variance,
        threshold=corr_threshold,
        priority=priority,
    )
    LOGGER.info(
        "Correlation >= %.2f : %d variables conservees, %d retirees",
        corr_threshold,
        len(kept_corr),
        len(dropped_corr),
    )

    scores = add_composite_score(scores, features=kept_corr)
    ranking = (
        scores[scores["feature"].isin(kept_corr)]
        .sort_values(["composite_score", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    ranked_features = ranking["feature"].tolist()
    if not ranked_features:
        raise ValueError("Toutes les variables ont ete retirees par les filtres.")

    curve = evaluate_curve(train, ranked_features, cfg, label_col=label_col)
    selected_k, selection_rule = choose_feature_count(curve, cfg)
    selected = ranked_features[:selected_k]

    top_k = int(cfg.get("selection.top_k_report", 15))
    methods: dict[str, list[str]] = {}
    for method in SCORE_COLUMNS:
        order = scores[scores["feature"].isin(kept_corr)].sort_values(
            method, ascending=False
        )
        methods[method] = order["feature"].head(top_k).tolist()

    overlap_k = max(5, min(selected_k, len(kept_corr)))
    method_sets = {key: set(values[:overlap_k]) for key, values in methods.items()}
    overlap = {
        "k": overlap_k,
        "jaccard_mi_rf": _jaccard(method_sets["mutual_information"], method_sets["rf_importance"]),
        "jaccard_mi_anova": _jaccard(method_sets["mutual_information"], method_sets["anova_f"]),
        "jaccard_rf_anova": _jaccard(method_sets["rf_importance"], method_sets["anova_f"]),
        "selected_covered_by_rf": len(set(selected) & set(methods["rf_importance"])) / max(1, len(selected)),
        "selected_covered_by_mi": len(set(selected) & set(methods["mutual_information"])) / max(1, len(selected)),
        "selected_covered_by_anova": len(set(selected) & set(methods["anova_f"])) / max(1, len(selected)),
    }

    sensitive = list(cfg.get("data.sensitive_columns", []))
    ablation = pd.DataFrame()
    if cfg.get("selection.run_ablation", True):
        configs = build_ablation_configs(selected, features, sensitive)
        ablation = run_ablation(train, configs, cfg, label_col=label_col)
    else:
        ablation = pd.DataFrame(
            columns=["configuration", "n_features", "f1_macro_mean", "f1_macro_std", "n_splits", "seconds"]
        )

    elapsed = time.perf_counter() - start
    selected_set = set(selected)
    summary = {
        "n_input_features": len(features),
        "variance": {
            "threshold": variance_threshold,
            "n_kept": len(kept_variance),
            "n_dropped": len(dropped_variance),
            "dropped": dropped_variance,
        },
        "correlation": {
            "threshold": corr_threshold,
            "n_kept": len(kept_corr),
            "n_dropped": len(dropped_corr),
            "dropped": dropped_corr,
        },
        "n_selected": len(selected),
        "selected_features": selected,
        "selection_rule": selection_rule,
        "top_k_by_method": methods,
        "overlap": overlap,
        "ranking": [
            {
                "feature": row.feature,
                "composite_score": float(row.composite_score),
                "mutual_information": float(row.mutual_information),
                "rf_importance": float(row.rf_importance),
                "anova_f": float(row.anova_f),
                "selected": bool(row.feature in selected_set),
            }
            for row in ranking.itertuples(index=False)
        ],
        "cv_seconds": elapsed,
        "random_state": seed,
    }

    LOGGER.info(
        "Selection terminee : %d variables retenues (F1 macro CV %.4f) en %.1f s",
        len(selected),
        selection_rule.get("chosen_f1_macro", float("nan")),
        elapsed,
    )
    return {
        "summary": summary,
        "scores": scores,
        "curve": curve,
        "ablation": ablation,
        "selected_features": selected,
        "selected_k": len(selected),
    }


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)
