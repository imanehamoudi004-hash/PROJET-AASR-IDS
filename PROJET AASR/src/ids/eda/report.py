"""Analyse exploratoire (EDA) orientee detection d'intrusion.

Produit un ensemble de tableaux CSV, de figures PNG et un rapport Markdown
synthetique. L'objectif n'est pas seulement de "faire joli" : chaque analyse
repond a une question du rapport technique.

- Distribution des classes -> quantification du desequilibre.
- Qualite (NaN, inf, constantes, doublons) -> justification du nettoyage.
- Correlations -> redondance et futures variables a supprimer.
- Mutual information -> variables porteuses de signal.
- Signatures par famille -> interpretation metier (paquets, duree, drapeaux).
- AUC mono-feature -> detection des variables qui "expliquent tout" (fuite).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # pas d'affichage interactif : compatible serveur/CI

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

from ids.config import Config
from ids.labels import family_sort_key
from ids.utils import format_int, save_json

LOGGER = logging.getLogger(__name__)

NORMAL_COLOR = "#2e7d32"
ATTACK_COLORS = "#c62828"


# --------------------------------------------------------------------------- utils
def _prepare_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.autolayout": False,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "font.family": "DejaVu Sans",
        }
    )


def _save_figure(fig: plt.Figure, path: Path, dpi: int = 150) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    LOGGER.info("Figure enregistree : %s", path.name)
    return path


def _family_order(series: pd.Series) -> list[str]:
    present = [str(v) for v in series.dropna().unique()]
    return sorted(present, key=family_sort_key)


def _colors_for(order: list[str]) -> list[str]:
    palette = sns.color_palette("rocket", n_colors=max(len(order) - 1, 1))
    colors = []
    attack_idx = 0
    for family in order:
        if family == "Normal":
            colors.append(NORMAL_COLOR)
        else:
            colors.append(palette[attack_idx % len(palette)])
            attack_idx += 1
    return colors


def class_distribution_table(df: pd.DataFrame, label_col: str = "label_family") -> pd.DataFrame:
    counts = df[label_col].value_counts()
    total = counts.sum()
    table = pd.DataFrame(
        {
            "family": counts.index.astype(str),
            "count": counts.to_numpy(),
        }
    )
    table["percentage"] = 100 * table["count"] / max(total, 1)
    table["majority_to_class_ratio"] = table["count"].max() / table["count"].clip(lower=1)
    table["order"] = table["family"].map(lambda x: family_sort_key(x))
    table = table.sort_values(["order", "count"], ascending=[True, False]).drop(columns="order")
    return table.reset_index(drop=True)


def raw_label_table(df: pd.DataFrame, raw_col: str = "Label") -> pd.DataFrame:
    counts = df[raw_col].astype(str).value_counts()
    total = counts.sum()
    table = counts.rename_axis("raw_label").reset_index(name="count")
    table["percentage"] = 100 * table["count"] / max(total, 1)
    table["family"] = (
        df.groupby(raw_col, observed=True)["label_family"].agg(lambda s: s.mode().iloc[0])
        .reindex(table["raw_label"])
        .to_numpy()
    )
    return table.sort_values("count", ascending=False).reset_index(drop=True)


def feature_quality_table(
    df: pd.DataFrame, features: list[str], sample_size: int = 50000
) -> pd.DataFrame:
    sample = df[features].head(min(sample_size, len(df)))
    rows = []
    n = max(len(df), 1)
    for column in features:
        values = df[column]
        numeric = values.to_numpy(dtype=float, na_value=np.nan)
        rows.append(
            {
                "feature": column,
                "dtype": str(values.dtype),
                "missing": int(values.isna().sum()),
                "missing_pct": 100 * values.isna().sum() / n,
                "inf": int(np.isinf(numeric).sum()),
                "n_unique": int(values.nunique(dropna=True)),
                "zeros_pct": 100 * float((values == 0).sum()) / n,
                "mean": float(np.nanmean(values.to_numpy(dtype=float, na_value=np.nan))),
                "std": float(np.nanstd(values.to_numpy(dtype=float, na_value=np.nan))),
                "min": float(np.nanmin(values.to_numpy(dtype=float, na_value=np.nan))),
                "median": float(np.nanmedian(values.to_numpy(dtype=float, na_value=np.nan))),
                "max": float(np.nanmax(values.to_numpy(dtype=float, na_value=np.nan))),
                "skew_sample": float(sample[column].skew()),
            }
        )
    return pd.DataFrame(rows).sort_values(["missing", "inf"], ascending=False)


# ------------------------------------------------------------------------ figures
def plot_class_distribution(
    df: pd.DataFrame, path: Path, label_col: str = "label_family", dpi: int = 150
) -> pd.DataFrame:
    table = class_distribution_table(df, label_col)
    order = table["family"].tolist()[::-1]
    counts = table.set_index("family")["count"].reindex(order)
    pcts = table.set_index("family")["percentage"].reindex(order)
    colors = _colors_for(order)[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(15, max(4.5, 0.55 * len(order))))
    for ax, scale in zip(axes, ("linear", "log"), strict=False):
        bars = ax.barh(counts.index, counts.values, color=colors, edgecolor="white")
        ax.set_xscale(scale)
        ax.set_title(
            "Distribution des classes (echelle lineaire)"
            if scale == "linear"
            else "Distribution des classes (echelle log)"
        )
        ax.set_xlabel("Nombre de flux")
        for bar, count, pct in zip(bars, counts.values, pcts.values, strict=False):
            offset = max(counts.max() * 0.01, 1) if scale == "linear" else 1.08
            ax.text(
                bar.get_width() * (1.01 if scale == "log" else 1.0) + (offset if scale == "linear" else 0),
                bar.get_y() + bar.get_height() / 2,
                f"{format_int(count)} ({pct:.2f} %)",
                va="center",
                fontsize=8,
            )
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle(
        "CIC-IDS2017 - desequilibre des classes (Les attaques rares sont noyees dans BENIGN)",
        fontsize=14,
        y=1.02,
    )
    fig.tight_layout()
    _save_figure(fig, path, dpi)
    return table


def plot_quality(
    quality: pd.DataFrame,
    cleaning_report: dict[str, Any],
    path: Path,
    n_rows: int,
    dpi: int = 150,
    top_n: int = 20,
) -> None:
    """Deux panneaux : NaN restants (imputes ensuite) et inf detectes au nettoyage."""
    missing = quality[quality["missing"] > 0].sort_values("missing_pct", ascending=False)
    inf_map = cleaning_report.get("inf", {}).get("by_column", {})
    inf = pd.DataFrame(
        [{"feature": feature, "inf": count} for feature, count in inf_map.items()]
    ).sort_values("inf", ascending=False)

    if missing.empty and inf.empty:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "Aucune valeur manquante ou infinie detectee apres nettoyage.\n"
            "Voir le rapport de nettoyage pour les volumes supprimes/imputes.",
            ha="center",
            va="center",
            fontsize=11,
            wrap=True,
        )
        _save_figure(fig, path, dpi)
        return

    fig, axes = plt.subplots(1, 2, figsize=(15, max(4, 0.35 * max(len(missing), len(inf), 1))))
    ax = axes[0]
    if missing.empty:
        ax.axis("off")
        ax.text(0.5, 0.5, "Aucun NaN restant", ha="center", va="center")
    else:
        top = missing.head(top_n)
        ax.barh(np.arange(len(top)), top["missing_pct"], color="#ef6c00")
        ax.set_yticks(np.arange(len(top)), top["feature"], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Valeurs manquantes (%)")
        ax.set_title("NaN restants apres conversion des inf\n(imputes par la mediane du train)")
        for i, (_, row) in enumerate(top.iterrows()):
            ax.text(row["missing_pct"] + 0.01, i, f"{int(row['missing'])}", va="center", fontsize=7)

    ax = axes[1]
    if inf.empty:
        ax.axis("off")
        ax.text(0.5, 0.5, "Aucune valeur infinie detectee", ha="center", va="center")
    else:
        top_inf = inf.head(top_n)
        ax.barh(np.arange(len(top_inf)), top_inf["inf"], color="#6a1b9a")
        ax.set_yticks(np.arange(len(top_inf)), top_inf["feature"], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Occurrences de valeurs infinies")
        ax.set_title("Valeurs infinies converties en NaN")
        for i, (_, row) in enumerate(top_inf.iterrows()):
            ax.text(row["inf"] + 0.5, i, f"{int(row['inf'])}", va="center", fontsize=7)

    fig.suptitle(f"Qualite des donnees - {format_int(n_rows)} lignes analysees", fontsize=14)
    fig.tight_layout()
    _save_figure(fig, path, dpi)


def plot_correlation_heatmap(
    df: pd.DataFrame,
    features: list[str],
    path: Path,
    max_features: int = 40,
    sample_size: int = 50000,
    dpi: int = 150,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Heatmap de Spearman sur les variables les plus informatives."""
    sample = df.sample(n=min(sample_size, len(df)), random_state=seed)
    selected = features[:max_features]
    matrix = sample[selected].replace([np.inf, -np.inf], np.nan)
    matrix = matrix.fillna(matrix.median(numeric_only=True))

    corr = matrix.corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool))
    size = max(8, 0.32 * len(selected) + 4)
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.2,
        cbar_kws={"shrink": 0.7, "label": "Correlation de Spearman"},
        ax=ax,
    )
    ax.set_title(
        f"Matrice de correlation (Spearman) - {len(selected)} variables les plus informatives"
    )
    fig.tight_layout()
    _save_figure(fig, path, dpi)

    upper = corr.where(~mask)
    pairs = (
        upper.stack()
        .rename("correlation")
        .reset_index()
        .rename(columns={"level_0": "feature_a", "level_1": "feature_b"})
    )
    pairs["abs_correlation"] = pairs["correlation"].abs()
    pairs = pairs.sort_values("abs_correlation", ascending=False).reset_index(drop=True)
    return corr, pairs


def compute_mutual_information(
    df: pd.DataFrame,
    features: list[str],
    label_col: str = "label_family",
    sample_size: int = 50000,
    seed: int = 42,
) -> pd.DataFrame:
    sample = df.sample(n=min(sample_size, len(df)), random_state=seed)
    X = sample[features].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    y = sample[label_col].astype(str)
    mi = mutual_info_classif(X, y, discrete_features=False, random_state=seed)
    table = pd.DataFrame({"feature": features, "mutual_information": mi})
    table["mi_ratio"] = table["mutual_information"] / max(table["mutual_information"].max(), 1e-12)
    return table.sort_values("mutual_information", ascending=False).reset_index(drop=True)


def plot_top_feature_distributions(
    df: pd.DataFrame,
    features: list[str],
    path: Path,
    label_col: str = "label_family",
    top_n: int = 12,
    sample_size: int = 50000,
    dpi: int = 150,
    seed: int = 42,
) -> None:
    """Boxplots par famille, valeurs bornees aux percentiles 1-99 pour la lisibilite."""
    selected = features[:top_n]
    if not selected:
        return
    order = _family_order(df[label_col])
    sample = df.sample(n=min(sample_size, len(df)), random_state=seed)
    n_cols = 3
    n_rows = int(np.ceil(len(selected) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3.6 * n_rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, feature in zip(axes, selected, strict=False):
        values = sample[feature].replace([np.inf, -np.inf], np.nan)
        low, high = values.quantile([0.01, 0.99])
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            low, high = values.min(), values.max()
        clipped = values.clip(low, high)
        plot_df = pd.DataFrame({label_col: sample[label_col].astype(str), "value": clipped})
        sns.boxplot(
            data=plot_df,
            x=label_col,
            y="value",
            order=order,
            hue=label_col,
            palette=dict(zip(order, _colors_for(order), strict=False)),
            showfliers=False,
            linewidth=0.8,
            ax=ax,
            legend=False,
        )
        ax.set_title(feature, fontsize=10)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.set_ylabel("")

    for ax in axes[len(selected) :]:
        ax.axis("off")
    fig.suptitle(
        "Distribution des variables les plus informatives par famille "
        "(valeurs bornees P1-P99)",
        fontsize=14,
        y=1.005,
    )
    fig.tight_layout()
    _save_figure(fig, path, dpi)


def plot_attack_signatures(
    df: pd.DataFrame,
    features: list[str],
    path: Path,
    label_col: str = "label_family",
    top_n: int = 15,
    sample_size: int = 50000,
    dpi: int = 150,
    seed: int = 42,
) -> pd.DataFrame:
    """Heatmap des medianes standardisees (robe) par famille."""
    selected = features[:top_n]
    sample = df.sample(n=min(sample_size, len(df)), random_state=seed)
    work = sample[selected + [label_col]].replace([np.inf, -np.inf], np.nan)
    med = work[selected].median()
    q1 = work[selected].quantile(0.25)
    q3 = work[selected].quantile(0.75)
    scale = (q3 - q1).replace(0, np.nan)
    scale = scale.fillna(work[selected].std().replace(0, 1.0)).replace(0, 1.0)

    families = _family_order(work[label_col])
    rows = {}
    for family in families:
        subset = work.loc[work[label_col].astype(str) == family, selected]
        rows[family] = (subset.median() - med) / scale
    signature = pd.DataFrame(rows).T.fillna(0.0)

    fig, ax = plt.subplots(figsize=(max(10, 0.65 * len(selected) + 4), max(5, 0.6 * len(families) + 2)))
    sns.heatmap(
        signature,
        cmap="vlag",
        center=0,
        vmin=-4,
        vmax=4,
        linewidths=0.3,
        cbar_kws={"label": "Mediane standardisee (IQR)"},
        ax=ax,
    )
    ax.set_title("Signature des familles d'attaques (variables les plus informatives)")
    ax.set_ylabel("")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    fig.tight_layout()
    _save_figure(fig, path, dpi)
    return signature


def single_feature_leakage(
    df: pd.DataFrame,
    features: list[str],
    label_col: str = "label_family",
    sample_size: int = 30000,
    min_positives: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """AUC one-vs-rest de chaque variable pour chaque famille d'attaque.

    Une AUC > 0.98 signifie qu'un **simple seuil** sur cette variable separe
    presque parfaitement l'attaque du reste. Ce n'est pas forcement une fuite
    (certaines attaques sont triviales a detecter), mais c'est un signal fort :
    a verifier avant de conclure que le modele est "excellent".
    """
    sample = df.sample(n=min(sample_size, len(df)), random_state=seed)
    X = sample[features].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    labels = sample[label_col].astype(str)
    families = [f for f in _family_order(labels) if f != "Normal"]

    rows = []
    for family in families:
        y = (labels == family).astype(int)
        if y.sum() < min_positives or y.nunique() < 2:
            continue
        for feature in features:
            values = X[feature].to_numpy()
            if np.nanstd(values) == 0:
                continue
            try:
                auc = roc_auc_score(y, values)
            except ValueError:
                continue
            rows.append(
                {
                    "family": family,
                    "feature": feature,
                    "auc": float(auc),
                    "separation": float(max(auc, 1 - auc)),
                    "direction": "high" if auc >= 0.5 else "low",
                    "n_positives": int(y.sum()),
                }
            )
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.sort_values("separation", ascending=False).reset_index(drop=True)


def plot_leakage(
    leakage: pd.DataFrame,
    path: Path,
    threshold: float = 0.98,
    top_n: int = 20,
    dpi: int = 150,
) -> None:
    if leakage.empty:
        return
    top = leakage.head(top_n).copy()
    top["label"] = top["family"] + " | " + top["feature"]
    colors = [
        "#b71c1c" if score >= threshold else "#ef9a9a" for score in top["separation"]
    ]
    fig, ax = plt.subplots(figsize=(11, max(4, 0.35 * len(top))))
    bars = ax.barh(top["label"][::-1], top["separation"][::-1], color=colors[::-1])
    ax.axvline(threshold, color="#b71c1c", linestyle="--", linewidth=1)
    ax.set_xlim(0.5, 1.005)
    ax.set_xlabel("AUC one-vs-rest (maximum entre sens et anti-sens)")
    ax.set_title(
        "Pouvoir discriminant d'une seule variable (seuil = "
        f"{threshold:.2f} : a investiguer)"
    )
    for bar, score in zip(bars, top["separation"][::-1], strict=False):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{score:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    _save_figure(fig, path, dpi)


def plot_duplicate_impact(
    cleaning_report: dict[str, Any], path: Path, dpi: int = 150
) -> None:
    """Compare les effectifs par classe avant/apres deduplication."""
    exact = cleaning_report.get("duplicates", {}).get("exact", {})
    before = exact.get("per_class_before", {})
    after = exact.get("per_class_after", {})
    if not before or not after:
        return
    families = [f for f in before if f in after]
    families = sorted(families, key=family_sort_key)
    before_vals = np.array([before[f] for f in families], dtype=float)
    after_vals = np.array([after[f] for f in families], dtype=float)
    removed = before_vals - after_vals

    fig, ax = plt.subplots(figsize=(11, max(4, 0.5 * len(families))))
    y = np.arange(len(families))
    ax.barh(y, after_vals, color="#90caf9", label="Conserves")
    ax.barh(y, removed, left=after_vals, color="#e53935", label="Doublons supprimes")
    ax.set_yticks(y, families)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Nombre de flux (echelle log)")
    ax.set_title("Impact de la deduplication sur les effectifs par classe")
    for i, (kept, drop) in enumerate(zip(after_vals, removed, strict=False)):
        ax.text(kept + drop, i, f" -{int(drop)}", va="center", fontsize=8)
    ax.legend(loc="lower right")
    fig.tight_layout()
    _save_figure(fig, path, dpi)


def plot_capture_days(
    df: pd.DataFrame, path: Path, metadata: dict[str, Any] | None = None, dpi: int = 150
) -> None:
    if "capture_day" not in df.columns or df["capture_day"].nunique() <= 1:
        return
    table = pd.crosstab(df["capture_day"], df["label_family"])
    order = [c for c in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"] if c in table.index]
    table = table.reindex(order)
    fig, ax = plt.subplots(figsize=(11, 5))
    table.plot(kind="bar", stacked=True, ax=ax, colormap="tab20", width=0.75)
    ax.set_title("Repartition des familles par jour de capture")
    ax.set_xlabel("")
    ax.set_ylabel("Nombre de flux")
    ax.legend(title="Famille", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    _save_figure(fig, path, dpi)


# ------------------------------------------------------------------------- rapport
def _md_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df.empty:
        return "_Aucune donnee._\n"
    view = df.head(max_rows).copy()
    header = "| " + " | ".join(str(c) for c in view.columns) + " |"
    sep = "| " + " | ".join("---" for _ in view.columns) + " |"
    rows = []
    for _, row in view.iterrows():
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(f"{value:.4g}")
            else:
                cells.append(str(value))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows]) + "\n"


def write_eda_report(
    path: Path,
    *,
    df: pd.DataFrame,
    metadata: dict[str, Any],
    cleaning_report: dict[str, Any],
    class_table: pd.DataFrame,
    quality: pd.DataFrame,
    mi_table: pd.DataFrame,
    corr_pairs: pd.DataFrame,
    leakage: pd.DataFrame,
    cfg: Config,
) -> Path:
    origin = metadata.get("origin", "unknown")
    warning = metadata.get("warning", "")
    final = cleaning_report.get("final", {})
    dup = cleaning_report.get("duplicates", {})
    inf = cleaning_report.get("inf", {})
    nan = cleaning_report.get("nan", {})

    threshold = cfg.get("eda.leakage_auc_threshold", 0.98)
    suspicious = leakage[leakage["separation"] >= threshold] if not leakage.empty else leakage
    top_pairs = corr_pairs[corr_pairs["abs_correlation"] >= 0.9].head(15)

    lines = [
        "# Rapport EDA - AASR-IDS",
        "",
        f"**Origine des donnees** : `{origin}`",
        "",
    ]
    if warning:
        lines += [f"> **AVERTISSEMENT** : {warning}", ""]
    lines += [
        f"- Lignes analysees (apres nettoyage) : **{format_int(len(df))}**",
        f"- Features numeriques : **{final.get('n_features', 'n/a')}**",
        f"- Classes : **{len(class_table)}**",
        "",
        "## 1. Distribution des classes",
        "",
        "![Distribution des classes](../figures/01_class_distribution.png)",
        "",
        _md_table(class_table),
        "",
        f"Le ratio entre la classe majoritaire et la classe minoritaire est de "
        f"**{class_table['count'].max() / max(class_table['count'].min(), 1):.1f}:1**. "
        "Ce desequilibre interdit de conclure sur l'accuracy : un modele qui predit "
        "toujours `Normal` obtiendrait deja un score eleve. Les metriques principales "
        "seront donc le rappel par classe, le F1 macro et la PR-AUC.",
        "",
        "## 2. Qualite des donnees",
        "",
        f"- Valeurs infinies remplacees par NaN : **{format_int(inf.get('cells', 0))}** "
        f"dans {len(inf.get('by_column', {}))} variable(s).",
        f"- Cellules NaN avant imputation : **{format_int(nan.get('cells_before', 0))}** "
        f"sur {format_int(nan.get('rows_with_any_nan', 0))} lignes.",
        f"- Doublons exacts supprimes : **{format_int(dup.get('exact', {}).get('rows_dropped', 0))}**.",
        f"- Doublons a labels contradictoires supprimes : "
        f"**{format_int(dup.get('conflicting', {}).get('rows_dropped', 0))}**.",
        f"- Colonnes dupliquees supprimees : **{len(cleaning_report.get('duplicate_columns', []))}**.",
        f"- Colonnes constantes supprimees : **{len(cleaning_report.get('constant_columns', []))}**.",
        "",
        "![Qualite des donnees](../figures/02_quality.png)",
        "",
        "### Variables les plus incompletes",
        "",
        _md_table(quality[quality["missing"] > 0].head(15)[
            ["feature", "missing", "missing_pct", "inf", "zeros_pct", "skew_sample"]
        ]),
        "",
        "## 3. Correlations et redondance",
        "",
        "![Matrice de correlation](../figures/03_correlation_heatmap.png)",
        "",
        "Paires de variables dont |rho| >= 0.9 (candidates a suppression) :",
        "",
        _md_table(top_pairs[["feature_a", "feature_b", "correlation"]]),
        "",
        "## 4. Variables les plus informatives (information mutuelle)",
        "",
        "![Distributions des top variables](../figures/04_top_features.png)",
        "",
        _md_table(mi_table.head(20)),
        "",
        "## 5. Signatures des familles d'attaques",
        "",
        "![Signatures](../figures/05_attack_signatures.png)",
        "",
        "Lecture : une case rouge signifie que la mediane de la famille est superieure "
        "a la mediane globale (en unites d'IQR), une case bleue l'inverse. Ces motifs "
        "doivent etre coherents avec la connaissance reseau (ex. PortScan = duree "
        "courte, peu de paquets, drapeau SYN).",
        "",
        "## 6. Detection de fuite de donnees",
        "",
        "![Pouvoir discriminant mono-variable](../figures/06_leakage.png)",
        "",
        f"Variables separees presque parfaitement par un seul seuil "
        f"(AUC >= {threshold:.2f}) : **{len(suspicious)}** couples (famille, variable).",
        "",
        _md_table(suspicious.head(20)[
            ["family", "feature", "auc", "direction", "n_positives"]
        ]),
        "",
        "**Interpretation critique.** Une AUC mono-variable elevee n'est pas une preuve "
        "de fuite : certaines attaques (PortScan, DoS volumetrique) sont triviales a "
        "detecter. En revanche, si une variable comme `Destination Port` isole une "
        "famille, le modele apprend surtout un artefact du banc d'essai. Les vrais "
        "risques de fuite sont : (i) doublons exacts entre train et test, (ii) adresses "
        "IP et timestamps, (iii) captures repetees du meme scenario, (iv) features "
        "calculees apres coup. Les trois premiers sont traites dans ce pipeline ; le "
        "quatrieme doit etre verifie dans CICFlowMeter.",
        "",
        "## 7. Comptes rendus par jour de capture",
        "",
    ]
    if "capture_day" in df.columns and df["capture_day"].nunique() > 1:
        lines += [
            "![Repartition par jour](../figures/07_capture_days.png)",
            "",
            "Les attaques ne sont pas reparties uniformement entre les jours. Un split "
            "aleatoire place donc des flux quasi identiques du meme scenario de part et "
            "d'autre de la frontiere train/test. Le split par jour (`split.strategy=group`) "
            "est la variante honnete pour mesurer la generalisation ; il peut toutefois "
            "laisser certaines classes absentes du train.",
            "",
        ]
    else:
        lines += [
            "_Un seul jour de capture (ou jeu synthetique) : le split par groupe n'apporte "
            "pas d'information supplementaire ici._",
            "",
        ]

    lines += [
        "## 8. Conclusions operationnelles",
        "",
        "1. Le desequilibre impose des metriques par classe et un seuil de decision "
        "metier (pas seulement argmax).",
        "2. Les doublons et les colonnes identifiantes doivent etre traites avant "
        "toute validation croisee.",
        "3. Les variables a tres fort pouvoir discriminant mono-variable doivent etre "
        "testees en ablation (avec/sans) pour mesurer la part d'artefact.",
        "4. Les classes rares (< 30 flux) sont supprimees ou fusionnees : elles ne "
        "permettent pas un apprentissage statistiquement fiable.",
        "",
        f"_Rapport genere automatiquement depuis `{cfg.source.name}`._",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Rapport EDA ecrit : %s", path)
    return path


# ------------------------------------------------------------------------- driver
def run_eda(
    df: pd.DataFrame,
    cfg: Config,
    metadata: dict[str, Any],
    cleaning_report: dict[str, Any],
) -> dict[str, Any]:
    """Execute toute l'EDA et ecrit figures, tableaux et rapport."""
    _prepare_style()
    figures = cfg.paths["figures"]
    tables = cfg.paths["tables"]
    eda_dir = cfg.paths["eda"]
    for folder in (figures, tables, eda_dir):
        folder.mkdir(parents=True, exist_ok=True)

    seed = cfg.get("project.random_state", 42)
    dpi = cfg.get("eda.figure_dpi", 150)
    sample_size = cfg.get("eda.sample_for_plots", 50000)
    top_n = cfg.get("eda.top_features", 12)
    max_corr = cfg.get("eda.max_corr_features", 40)
    threshold = cfg.get("eda.leakage_auc_threshold", 0.98)

    features = cleaning_report.get("final", {}).get("features") or [
        c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
    ]

    LOGGER.info("EDA : distribution des classes")
    class_table = plot_class_distribution(df, figures / "01_class_distribution.png", dpi=dpi)
    raw_table = raw_label_table(df)
    class_table.to_csv(tables / "class_distribution.csv", index=False)
    raw_table.to_csv(tables / "raw_label_distribution.csv", index=False)

    LOGGER.info("EDA : qualite des features")
    quality = feature_quality_table(df, features, sample_size=sample_size)
    quality.to_csv(tables / "feature_quality.csv", index=False)
    plot_quality(
        quality, cleaning_report, figures / "02_quality.png", n_rows=len(df), dpi=dpi
    )

    LOGGER.info("EDA : information mutuelle")
    mi_table = compute_mutual_information(df, features, sample_size=sample_size, seed=seed)
    mi_table.to_csv(tables / "mutual_information.csv", index=False)
    informative = mi_table["feature"].tolist()

    LOGGER.info("EDA : distributions des top variables")
    plot_top_feature_distributions(
        df, informative, figures / "04_top_features.png", top_n=top_n,
        sample_size=sample_size, dpi=dpi, seed=seed,
    )

    LOGGER.info("EDA : correlations")
    _, corr_pairs = plot_correlation_heatmap(
        df, informative, figures / "03_correlation_heatmap.png",
        max_features=max_corr, sample_size=sample_size, dpi=dpi, seed=seed,
    )
    corr_pairs.to_csv(tables / "correlation_top_pairs.csv", index=False)
    corr_pairs[corr_pairs["abs_correlation"] >= 0.9].to_csv(
        tables / "correlation_high_pairs.csv", index=False
    )

    LOGGER.info("EDA : signatures par famille")
    signature = plot_attack_signatures(
        df, informative, figures / "05_attack_signatures.png", top_n=15,
        sample_size=sample_size, dpi=dpi, seed=seed,
    )
    signature.to_csv(tables / "attack_signatures.csv")

    LOGGER.info("EDA : detection mono-variable de fuite")
    leakage = single_feature_leakage(
        df, features, sample_size=min(sample_size, 30000), seed=seed
    )
    leakage.to_csv(tables / "single_feature_leakage.csv", index=False)
    plot_leakage(leakage, figures / "06_leakage.png", threshold=threshold, dpi=dpi)

    plot_duplicate_impact(cleaning_report, figures / "08_duplicate_impact.png", dpi=dpi)
    plot_capture_days(df, figures / "07_capture_days.png", metadata=metadata, dpi=dpi)

    suspicious = leakage[leakage["separation"] >= threshold] if not leakage.empty else leakage
    summary = {
        "origin": metadata.get("origin"),
        "warning": metadata.get("warning", ""),
        "rows": int(len(df)),
        "features": int(len(features)),
        "classes": class_table.to_dict(orient="records"),
        "imbalance_ratio": float(
            class_table["count"].max() / max(class_table["count"].min(), 1)
        ),
        "quality": {
            "inf_cells": int(cleaning_report.get("inf", {}).get("cells", 0)),
            "nan_cells": int(cleaning_report.get("nan", {}).get("cells_before", 0)),
            "duplicates_removed": int(
                cleaning_report.get("duplicates", {}).get("exact", {}).get("rows_dropped", 0)
            ),
            "conflicting_duplicates_removed": int(
                cleaning_report.get("duplicates", {}).get("conflicting", {}).get("rows_dropped", 0)
            ),
        },
        "top_mutual_information": mi_table.head(15).to_dict(orient="records"),
        "suspicious_single_feature": suspicious.head(25).to_dict(orient="records"),
        "high_correlation_pairs": corr_pairs[corr_pairs["abs_correlation"] >= 0.9]
        .head(25)
        .to_dict(orient="records"),
    }
    save_json(summary, eda_dir / "eda_summary.json")

    write_eda_report(
        eda_dir / "eda_report.md",
        df=df,
        metadata=metadata,
        cleaning_report=cleaning_report,
        class_table=class_table,
        quality=quality,
        mi_table=mi_table,
        corr_pairs=corr_pairs,
        leakage=leakage,
        cfg=cfg,
    )
    LOGGER.info("EDA terminee : %s", eda_dir)
    return summary
