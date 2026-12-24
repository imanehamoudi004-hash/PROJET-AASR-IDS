"""Utilitaires transverses : seed, JSON, hash de lignes, formatage."""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.util import hash_pandas_object


def set_seed(seed: int = 42) -> None:
    """Fixe les graines Python/NumPy (les modeles recoivent random_state)."""
    random.seed(seed)
    np.random.seed(seed)


def to_jsonable(value: Any) -> Any:
    """Convertit recursivement les types NumPy/Pandas en types serialisables JSON."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def save_json(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(to_jsonable(payload), fh, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def stratified_subsample_indices(
    y: np.ndarray | pd.Series,
    max_rows: int | None,
    seed: int = 42,
) -> np.ndarray:
    """Sous-echantillon stratifie avec au moins deux exemplaires par classe.

    Borne le cout des calculs (importance, validation croisee) sans faire
    disparaitre les classes rares.
    """
    y_array = np.asarray(y)
    n_rows = len(y_array)
    if max_rows is None or max_rows <= 0 or n_rows <= max_rows:
        return np.arange(n_rows)

    classes, counts = np.unique(y_array, return_counts=True)
    allocation = np.maximum(2, np.floor(counts * (max_rows / n_rows)).astype(int))
    allocation = np.minimum(allocation, counts)
    while allocation.sum() > max_rows:
        slack = allocation - 2
        if (slack <= 0).all():
            break
        allocation[int(np.argmax(slack))] -= 1

    rng = np.random.default_rng(seed)
    picks = [
        rng.choice(np.flatnonzero(y_array == cls), size=int(size), replace=False)
        for cls, size in zip(classes, allocation, strict=False)
    ]
    indices = np.concatenate(picks)
    rng.shuffle(indices)
    return indices[:max_rows]


def hash_rows(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Hash stable des valeurs d'une ligne (pour detecter les doublons exacts).

    Les colonnes sont triees pour que l'ordre des features n'influence pas le
    hash. Attention : ce hash porte sur les *features*, pas sur le label. Deux
    lignes identiques avec des labels differents revelent une incoherence de
    labellisation.
    """
    ordered = sorted(columns)
    return hash_pandas_object(df[ordered], index=False).astype("uint64")


def file_fingerprint(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Empreinte SHA-256 d'un fichier (pour tracer les donnees utilisees)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def timer(label: str, logger: Any | None = None) -> Iterator[dict[str, float]]:
    """Chronometre un bloc et logue la duree."""
    state: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield state
    finally:
        state["seconds"] = time.perf_counter() - start
        if logger is not None:
            logger.info("%s : %.2f s", label, state["seconds"])


def human_bytes(num_bytes: float) -> str:
    for unit in ("o", "Ko", "Mo", "Go", "To"):
        if abs(num_bytes) < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} Po"


def format_int(value: int | float) -> str:
    """Separe les milliers avec une espace insecable (lisibilite des rapports)."""
    return f"{int(value):,}".replace(",", " ")
