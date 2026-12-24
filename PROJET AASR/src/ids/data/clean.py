"""Nettoyage et audit qualite des donnees CIC-IDS2017.

Le nettoyage est **tracable** : chaque operation produit une entree du rapport
JSON (``reports/tables/cleaning_report.json``), afin de pouvoir justifier les
lignes supprimees dans le rapport technique.

Ordre des operations (important pour eviter les fuites) :

1. suppression des colonnes identifiantes / IP / timestamp configurees ;
2. normalisation des libelles -> famille d'attaque ;
3. inf -> NaN (comptage par colonne) ;
4. suppression eventuelle des lignes trop incompletes ;
5. detection et suppression des colonnes dupliquees / constantes ;
6. detection des doublons **sur les features** :
   a. ceux dont les labels se contredisent sont supprimes (label noise + fuite) ;
   b. les doublons exacts restants sont dedupliques (keep first) ;
7. traitement des classes rares (drop / merge / keep).

La deduplication est faite AVANT le split train/val/test. C'est le garde-fou
principal contre la fuite "meme flux dans train et test", qui explique une
grande partie des scores proches de 100 % dans la litterature CIC-IDS.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ids.config import Config
from ids.labels import UNKNOWN, find_mapping_collisions, to_family_series
from ids.utils import format_int, hash_rows

LOGGER = logging.getLogger(__name__)

# Colonnes de metadonnees qui ne doivent jamais entrer dans la matrice X.
NON_FEATURE_COLUMNS = {
    "Label",
    "label",
    "label_family",
    "source_file",
    "capture_day",
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Source Port",
    "Timestamp",
    "SimillarHTTP",
}


def infer_feature_columns(df: pd.DataFrame, cfg: Config) -> list[str]:
    """Liste les features numeriques utilisables (hors labels et metadonnees)."""
    protected = set(NON_FEATURE_COLUMNS)
    protected.add(cfg.get("data.label_column", "Label"))
    protected.add(cfg.get("data.source_file_column", "source_file"))
    protected.add(cfg.get("data.capture_day_column", "capture_day"))
    protected.update(cfg.get("data.drop_columns", []))

    features = []
    for column in df.columns:
        if column in protected or column.startswith("_"):
            continue
        if pd.api.types.is_numeric_dtype(df[column]):
            features.append(column)
    return features


def _distribution(series: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in series.value_counts(dropna=False).items()}


def find_duplicate_columns(
    df: pd.DataFrame,
    features: list[str],
    sample_size: int = 50000,
    threshold: float = 0.999,
) -> list[tuple[str, str]]:
    """Detecte des colonnes identiques (ex. ``Fwd Header Length`` et ``.1``).

    Le test se fait sur un echantillon pour la vitesse, puis il est confirme sur
    l'ensemble des lignes avant suppression.
    """
    if len(features) < 2:
        return []
    sample = df[features].head(min(sample_size, len(df)))
    hashes: dict[int, list[str]] = {}
    for column in features:
        digest = int(pd.util.hash_pandas_object(sample[column], index=False).sum())
        hashes.setdefault(digest, []).append(column)

    duplicates: list[tuple[str, str]] = []
    for columns in hashes.values():
        if len(columns) < 2:
            continue
        reference = columns[0]
        for candidate in columns[1:]:
            equal = (
                df[reference].fillna(-999999.0).to_numpy()
                == df[candidate].fillna(-999999.0).to_numpy()
            )
            if equal.mean() >= threshold:
                duplicates.append((candidate, reference))
    return duplicates


def clean_dataframe(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Nettoie le dataframe et retourne ``(df_propre, rapport)``."""
    label_column = cfg.get("data.label_column", "Label")
    family_map = cfg.get("labels.family_map", {})
    normal_labels = cfg.get("labels.normal_labels", ["BENIGN"])
    unknown_policy = cfg.get("data.unknown_label_policy", "other")

    collisions = find_mapping_collisions(family_map, normal_labels)
    if collisions:
        LOGGER.warning("Collisions dans le mapping des labels : %s", collisions)

    report: dict[str, Any] = {
        "initial": {"rows": int(len(df)), "columns": int(df.shape[1])},
        "label_mapping_collisions": collisions,
        "dropped_columns": [],
        "label_mapping": {},
        "unknown_labels": {},
        "inf": {},
        "nan": {},
        "duplicate_columns": [],
        "constant_columns": [],
        "duplicates": {},
        "rare_classes": {},
    }

    work = df.copy()

    # ---------------------------------------------------------------- 1. labels
    if label_column not in work.columns:
        raise KeyError(f"Colonne de label absente : {label_column}")
    work["Label"] = work[label_column].astype("string").str.strip()
    missing_labels = int(work["Label"].isna().sum())
    report["missing_label_rows"] = missing_labels
    if missing_labels:
        work = work.loc[work["Label"].notna()].copy()

    work["label_family"] = to_family_series(
        work["Label"], family_map, normal_labels, unknown_policy=unknown_policy
    )
    if unknown_policy == "drop":
        mask_unknown = work["label_family"].eq(UNKNOWN)
        report["unknown_labels"] = _distribution(work.loc[mask_unknown, "Label"])
        report["unknown_rows_dropped"] = int(mask_unknown.sum())
        work = work.loc[~mask_unknown].copy()
    else:
        mapped = to_family_series(
            work["Label"], family_map, normal_labels, unknown_policy="other"
        )
        report["unknown_labels"] = _distribution(work.loc[mapped.eq("Other"), "Label"])
        work["label_family"] = mapped

    report["label_mapping"] = {
        f"{raw} -> {family}": int(count)
        for (raw, family), count in work.groupby(["Label", "label_family"], observed=True)
        .size()
        .items()
    }

    # ------------------------------------------------- 2. colonnes interdites
    drop_columns = [c for c in cfg.get("data.drop_columns", []) if c in work.columns]
    if drop_columns:
        work = work.drop(columns=drop_columns)
        report["dropped_columns"] = drop_columns
        LOGGER.info("Colonnes exclues (fuite potentielle) : %s", drop_columns)

    features = infer_feature_columns(work, cfg)

    # ------------------------------------------------------------- 3. inf/NaN
    inf_by_column: dict[str, int] = {}
    inf_rows: set[int] = set()
    for column in features:
        values = work[column]
        if pd.api.types.is_numeric_dtype(values):
            mask = np.isinf(values.to_numpy(dtype=float, na_value=np.nan))
            count = int(mask.sum())
            if count:
                inf_by_column[column] = count
                inf_rows.update(work.index[mask].tolist())
                work.loc[work.index[mask], column] = np.nan
    report["inf"] = {
        "cells": int(sum(inf_by_column.values())),
        "by_column": inf_by_column,
        "rows_affected": len(inf_rows),
        "replaced_by_nan": True,
    }

    nan_before = work[features].isna()
    report["nan"]["cells_before"] = int(nan_before.sum().sum())
    report["nan"]["by_column"] = {
        column: int(count) for column, count in nan_before.sum().items() if count
    }
    report["nan"]["rows_with_any_nan"] = int(nan_before.any(axis=1).sum())
    report["nan"]["rows_by_class"] = {
        str(family): int(count)
        for family, count in work.loc[nan_before.any(axis=1), "label_family"].value_counts().items()
    }

    max_missing = float(cfg.get("data.max_missing_frac_per_row", 1.0))
    if max_missing < 1.0 and features:
        frac = work[features].isna().mean(axis=1)
        to_drop = frac > max_missing
        report["nan"]["rows_dropped_too_incomplete"] = int(to_drop.sum())
        work = work.loc[~to_drop].copy()

    if cfg.get("data.drop_na", False):
        before = len(work)
        work = work.dropna(subset=features).copy()
        report["nan"]["rows_dropped_any_nan"] = int(before - len(work))
    else:
        # L'imputation est realisee dans le pipeline, ajustee sur le train only.
        report["nan"]["policy"] = "impute_in_pipeline"

    # ------------------------------------- 4. colonnes dupliquees / constantes
    features = infer_feature_columns(work, cfg)
    duplicate_columns = find_duplicate_columns(work, features)
    if duplicate_columns:
        to_drop = [candidate for candidate, _ in duplicate_columns]
        work = work.drop(columns=to_drop)
        report["duplicate_columns"] = [
            {"dropped": candidate, "identical_to": reference}
            for candidate, reference in duplicate_columns
        ]
        features = infer_feature_columns(work, cfg)

    if cfg.get("data.drop_constant_columns", True):
        constant = [c for c in features if work[c].nunique(dropna=False) <= 1]
        if constant:
            work = work.drop(columns=constant)
            report["constant_columns"] = constant
            features = infer_feature_columns(work, cfg)

    if not features:
        raise ValueError("Aucune feature numerique exploitable apres nettoyage.")

    # ------------------------------------------------------- 5. doublons exacts
    if cfg.get("data.drop_exact_duplicates", True):
        row_hash = hash_rows(work, features)
        work["_row_hash"] = row_hash

        # 5a. doublons contradictoires : memes features, familles differentes.
        if cfg.get("data.drop_conflicting_duplicates", True):
            family_per_hash = work.groupby("_row_hash", observed=True)["label_family"].nunique()
            conflicting_hashes = family_per_hash[family_per_hash > 1].index
            mask_conflict = work["_row_hash"].isin(conflicting_hashes)
            conflicting_rows = int(mask_conflict.sum())
            if conflicting_rows:
                examples = (
                    work.loc[mask_conflict, ["Label", "label_family", "_row_hash"]]
                    .drop_duplicates()
                    .head(10)
                    .to_dict(orient="records")
                )
                report["duplicates"]["conflicting"] = {
                    "hash_groups": int(len(conflicting_hashes)),
                    "rows_dropped": conflicting_rows,
                    "examples": examples,
                    "explanation": (
                        "Features identiques mais labels differents : incoherence de "
                        "labellisation ou artefact de capture. Ces lignes sont retirees "
                        "car elles rendent la frontiere train/test non identifiable."
                    ),
                }
                work = work.loc[~mask_conflict].copy()
            else:
                report["duplicates"]["conflicting"] = {"hash_groups": 0, "rows_dropped": 0}

        # 5b. doublons exacts restants.
        before = len(work)
        per_class_before = _distribution(work["label_family"])
        work = work.drop_duplicates(subset=features, keep="first").copy()
        removed = before - len(work)
        report["duplicates"]["exact"] = {
            "rows_dropped": int(removed),
            "fraction_of_input": float(removed / max(before, 1)),
            "per_class_before": per_class_before,
            "per_class_after": _distribution(work["label_family"]),
        }
        work = work.drop(columns=["_row_hash"], errors="ignore")
    else:
        report["duplicates"]["exact"] = {"rows_dropped": 0, "disabled": True}

    # ------------------------------------------------------- 6. classes rares
    min_count = int(cfg.get("data.min_class_count", 30))
    policy = cfg.get("data.rare_class_policy", "drop")
    counts = work["label_family"].value_counts()
    rare = counts[counts < min_count].index.tolist()
    report["rare_classes"] = {
        "threshold": min_count,
        "policy": policy,
        "classes": {str(c): int(counts[c]) for c in rare},
    }
    if rare and policy == "drop":
        work = work.loc[~work["label_family"].isin(rare)].copy()
    elif rare and policy == "merge":
        work.loc[work["label_family"].isin(rare), "label_family"] = "Other"
    elif rare and policy == "keep":
        LOGGER.warning(
            "Classes sous le seuil conservees (risque d'echec de stratification) : %s",
            {c: int(counts[c]) for c in rare},
        )

    # --------------------------------------------------------------- 7. final
    work = work.reset_index(drop=True)
    features = infer_feature_columns(work, cfg)
    final_counts = work["label_family"].value_counts()
    report["final"] = {
        "rows": int(len(work)),
        "columns": int(work.shape[1]),
        "n_features": len(features),
        "features": features,
        "class_counts": _distribution(work["label_family"]),
        "imbalance_ratio": float(
            final_counts.max() / max(final_counts.min(), 1)
        ) if len(final_counts) else None,
        "retention_rate": float(len(work) / max(report["initial"]["rows"], 1)),
    }

    LOGGER.info(
        "Nettoyage : %s -> %s lignes (%.1f %% conservees), %d features",
        format_int(report["initial"]["rows"]),
        format_int(len(work)),
        100 * report["final"]["retention_rate"],
        len(features),
    )
    LOGGER.info("Distribution finale : %s", report["final"]["class_counts"])
    return work, report
