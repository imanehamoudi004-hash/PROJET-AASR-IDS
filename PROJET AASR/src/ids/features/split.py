"""Decoupage train/validation/test sans fuite de donnees.

Deux strategies sont proposees :

``stratified`` (defaut)
    Split aleatoire stratifie par famille. C'est la pratique dominante de la
    litterature CIC-IDS, mais elle place des flux du *meme scenario de capture*
    dans train et test. Apres deduplication exacte, il reste une proximite
    temporelle/reseau qui surestime la generalisation.

``group``
    Split par jour (ou fichier) de capture. C'est la mesure honnete de la
    generalisation a un nouveau scenario. Limite importante : dans CIC-IDS2017,
    certaines attaques n'existent qu'un seul jour (Web Attack le jeudi, Bot le
    vendredi). Un split par jour peut donc retirer une classe entiere du train.
    Le rapport liste explicitement ces classes.

Dans les deux cas, une purge finale supprime des ensembles d'evaluation toute
ligne dont les features existent deja dans le train (ceinture + bretelles apres
la deduplication globale).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from ids.config import Config
from ids.labels import family_sort_key
from ids.utils import format_int, hash_rows

LOGGER = logging.getLogger(__name__)


@dataclass
class SplitResult:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    report: dict[str, Any]


def encode_labels(
    df: pd.DataFrame, label_col: str = "label_family"
) -> tuple[pd.Series, list[str], dict[str, int]]:
    """Encode les familles en entiers, avec ``Normal`` = 0."""
    classes = sorted(df[label_col].astype(str).unique(), key=family_sort_key)
    mapping = {label: idx for idx, label in enumerate(classes)}
    return df[label_col].astype(str).map(mapping).astype(int), classes, mapping


def _class_counts(y: pd.Series, classes: list[str]) -> dict[str, int]:
    counts = y.value_counts()
    return {label: int(counts.get(label, 0)) for label in classes}


def _split_stratified(
    df: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    val_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(len(df))
    train_val_idx, test_idx = train_test_split(
        indices, test_size=test_size, stratify=y, random_state=seed
    )
    if val_size <= 0:
        return train_val_idx, np.array([], dtype=int), test_idx

    relative_val = val_size / max(1.0 - test_size, 1e-9)
    relative_val = float(np.clip(relative_val, 0.01, 0.99))
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=relative_val,
        stratify=y.iloc[train_val_idx],
        random_state=seed,
    )
    return train_idx, val_idx, test_idx


def _best_group_fold(
    df: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int,
    seed: int,
    classes: list[str],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Choisit le fold qui conserve le plus de classes et de volumes dans le train."""
    n_groups = groups.nunique()
    if n_groups < 2:
        return None
    n_splits = min(n_splits, n_groups)
    if n_splits < 2:
        return None
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    best: tuple[float, int, np.ndarray, np.ndarray] | None = None
    try:
        folds = list(splitter.split(df, y, groups))
    except ValueError as exc:
        LOGGER.warning("StratifiedGroupKFold impossible : %s", exc)
        return None

    for train_idx, test_idx in folds:
        train_labels = y.iloc[train_idx]
        counts = train_labels.value_counts()
        coverage = len([c for c in classes if counts.get(c, 0) > 0])
        min_count = int(counts.min()) if len(counts) else 0
        score = (coverage, min_count)
        if best is None or score > best[:2]:
            best = (coverage, min_count, train_idx, test_idx)

    if best is None:
        return None
    return best[2], best[3]


def split_dataset(
    df: pd.DataFrame,
    features: list[str],
    cfg: Config,
    label_col: str = "label_family",
) -> SplitResult:
    """Decoupe le dataset et documente les volumes, classes et purges."""
    test_size = float(cfg.get("split.test_size", 0.2))
    val_size = float(cfg.get("split.val_size", 0.1))
    strategy = cfg.get("split.strategy", "stratified")
    group_col = cfg.get("split.group_column", "capture_day")
    seed = cfg.get("project.random_state", 42)

    classes = sorted(df[label_col].astype(str).unique(), key=family_sort_key)
    y = df[label_col].astype(str)
    counts_before = _class_counts(y, classes)

    group_mode = strategy == "group" and group_col in df.columns and df[group_col].nunique() >= 3
    report: dict[str, Any] = {
        "requested_strategy": strategy,
        "effective_strategy": "group" if group_mode else "stratified",
        "group_column": group_col if group_mode else None,
        "test_size": test_size,
        "val_size": val_size,
        "random_state": seed,
        "classes": classes,
        "counts_before": counts_before,
        "warnings": [],
    }

    if group_mode:
        groups = df[group_col].astype(str)
        n_splits = max(2, int(round(1.0 / max(test_size, 0.05))))
        # D'abord isoler le test.
        first = _best_group_fold(df, y, groups, n_splits, seed, classes)
        if first is None:
            LOGGER.warning("Split groupe impossible, repli sur un split stratifie.")
            report["warnings"].append("group_split_failed_fallback_stratified")
            group_mode = False
        else:
            train_val_idx, test_idx = first
            if val_size > 0:
                # Puis isoler la validation dans le reste (groupes disjoints).
                rel = val_size / max(1.0 - test_size, 1e-9)
                remaining = df.iloc[train_val_idx]
                y_rem = y.iloc[train_val_idx]
                groups_rem = groups.iloc[train_val_idx]
                n_splits_val = max(2, int(round(1.0 / max(rel, 0.05))))
                second = _best_group_fold(
                    remaining, y_rem, groups_rem, n_splits_val, seed + 1, classes
                )
                if second is None:
                    train_idx = train_val_idx
                    val_idx = np.array([], dtype=int)
                    report["warnings"].append("validation_group_split_failed")
                else:
                    rel_train, rel_val = second
                    train_idx = train_val_idx[rel_train]
                    val_idx = train_val_idx[rel_val]
            else:
                train_idx = train_val_idx
                val_idx = np.array([], dtype=int)

    if not group_mode:
        train_idx, val_idx, test_idx = _split_stratified(
            df, y, test_size, val_size, seed
        )

    train = df.iloc[train_idx].copy()
    val = df.iloc[val_idx].copy() if len(val_idx) else df.iloc[[]].copy()
    test = df.iloc[test_idx].copy()

    # ------------------------------------------------- purge inter-ensembles
    purged = {"val": 0, "test": 0}
    if cfg.get("split.purge_cross_split_duplicates", True) and features:
        train_hashes = set(hash_rows(train, features).tolist())
        if len(val):
            mask = hash_rows(val, features).isin(train_hashes)
            purged["val"] = int(mask.sum())
            val = val.loc[~mask].copy()
        forbidden = set(train_hashes)
        if len(val):
            forbidden.update(hash_rows(val, features).tolist())
        mask = hash_rows(test, features).isin(forbidden)
        purged["test"] = int(mask.sum())
        test = test.loc[~mask].copy()
        if purged["val"] or purged["test"]:
            LOGGER.warning("Lignes purgees apres split : %s", purged)

    # ------------------------------------------------------------- rapport
    def counts(frame: pd.DataFrame) -> dict[str, int]:
        return _class_counts(frame[label_col].astype(str), classes)

    train_counts = counts(train)
    report.update(
        {
            "train_rows": int(len(train)),
            "val_rows": int(len(val)),
            "test_rows": int(len(test)),
            "train_pct": float(100 * len(train) / max(len(df), 1)),
            "val_pct": float(100 * len(val) / max(len(df), 1)),
            "test_pct": float(100 * len(test) / max(len(df), 1)),
            "train_counts": train_counts,
            "val_counts": counts(val),
            "test_counts": counts(test),
            "purged_duplicates": purged,
            "classes_missing_in_train": [c for c in classes if train_counts[c] == 0],
            "classes_under_30_in_train": [c for c in classes if 0 < train_counts[c] < 30],
        }
    )
    if group_mode:
        report["train_groups"] = sorted(train[group_col].astype(str).unique().tolist())
        report["val_groups"] = sorted(val[group_col].astype(str).unique().tolist())
        report["test_groups"] = sorted(test[group_col].astype(str).unique().tolist())
        if report["classes_missing_in_train"]:
            report["warnings"].append("classes_absentes_du_train")
            LOGGER.warning(
                "Classes absentes du train avec le split groupe : %s",
                report["classes_missing_in_train"],
            )

    LOGGER.info(
        "Split %s : train=%s, val=%s, test=%s",
        report["effective_strategy"],
        format_int(len(train)),
        format_int(len(val)),
        format_int(len(test)),
    )
    return SplitResult(train=train, val=val, test=test, report=report)


def assert_disjoint_features(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
) -> None:
    """Verifie qu'aucune ligne de val/test n'est identique a une ligne de train.

    Leve ``AssertionError`` si une fuite exacte subsiste. Utilise dans les tests
    et juste avant l'entrainement final.
    """
    train_hashes = set(hash_rows(train, features).tolist())
    for name, frame in (("val", val), ("test", test)):
        if len(frame) == 0:
            continue
        overlap = int(hash_rows(frame, features).isin(train_hashes).sum())
        if overlap:
            raise AssertionError(
                f"Fuite de donnees : {overlap} ligne(s) de {name} existent a l'identique dans train."
            )
