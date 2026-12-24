"""Lecture des CSV CIC-IDS2017/2018, normalisation et cache Parquet.

Points importants
-----------------
1. Les CSV CIC ont des noms de colonnes prefixés d'espaces (" Destination Port").
   On les nettoie systematiquement.
2. On ajoute ``source_file`` et ``capture_day`` : ces colonnes servent de
   *groupes* pour un split honnete (optionnel) et ne doivent jamais entrer dans X.
3. Un echantillonnage stratifie par fichier permet de travailler sur un
   echantillon representatif sans charger 2.8 M de lignes en memoire.
4. Le resultat est mis en cache en Parquet pour accelerer les relances.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from ids.config import Config
from ids.utils import format_int, human_bytes, save_json

LOGGER = logging.getLogger(__name__)

# Alias CSE-CIC-IDS2018 -> nomenclature CIC-IDS2017 (les principales colonnes).
COLUMN_ALIASES: dict[str, str] = {
    "Dst Port": "Destination Port",
    "Src Port": "Source Port",
    "Src IP": "Source IP",
    "Dst IP": "Destination IP",
    "Flow Byts/s": "Flow Bytes/s",
    "Flow Pkts/s": "Flow Packets/s",
    "Fwd Pkt Len Max": "Fwd Packet Length Max",
    "Fwd Pkt Len Min": "Fwd Packet Length Min",
    "Fwd Pkt Len Mean": "Fwd Packet Length Mean",
    "Fwd Pkt Len Std": "Fwd Packet Length Std",
    "Bwd Pkt Len Max": "Bwd Packet Length Max",
    "Bwd Pkt Len Min": "Bwd Packet Length Min",
    "Bwd Pkt Len Mean": "Bwd Packet Length Mean",
    "Bwd Pkt Len Std": "Bwd Packet Length Std",
    "Pkt Len Min": "Min Packet Length",
    "Pkt Len Max": "Max Packet Length",
    "Pkt Len Mean": "Packet Length Mean",
    "Pkt Len Std": "Packet Length Std",
    "Pkt Len Var": "Packet Length Variance",
    "Fwd Seg Size Avg": "Avg Fwd Segment Size",
    "Bwd Seg Size Avg": "Avg Bwd Segment Size",
    "Fwd Header Len": "Fwd Header Length",
    "Bwd Header Len": "Bwd Header Length",
    "Fwd Pkts/s": "Fwd Packets/s",
    "Bwd Pkts/s": "Bwd Packets/s",
    "Subflow Fwd Pkts": "Subflow Fwd Packets",
    "Subflow Fwd Byts": "Subflow Fwd Bytes",
    "Subflow Bwd Pkts": "Subflow Bwd Packets",
    "Subflow Bwd Byts": "Subflow Bwd Bytes",
    "Init Fwd Win Byts": "Init_Win_bytes_forward",
    "Init Bwd Win Byts": "Init_Win_bytes_backward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd",
    "Fwd Seg Size Min": "min_seg_size_forward",
}

STRING_METADATA_COLUMNS = {
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp",
    "SimillarHTTP",
    "source_file",
    "capture_day",
    "Label",
    "label",
    "label_family",
}


def read_csv_robust(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    """Lit un CSV avec fallback d'encodage et nettoyage des colonnes."""
    path = Path(path)
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(
                path,
                encoding=encoding,
                low_memory=False,
                nrows=nrows,
                on_bad_lines="skip",
            )
            if encoding != "utf-8-sig":
                LOGGER.warning("Fichier %s lu avec l'encodage %s", path.name, encoding)
            return normalize_columns(df, source=path)
        except UnicodeDecodeError as exc:  # pragma: no cover - depend du fichier
            last_error = exc
            continue
    raise UnicodeDecodeError("utf-8", b"", 0, 1, f"Impossible de decoder {path}: {last_error}")


def normalize_columns(df: pd.DataFrame, source: Path | None = None) -> pd.DataFrame:
    """Supprime BOM/espaces, applique les alias et dedoublonne les noms."""
    df = df.copy()
    cleaned: list[str] = []
    for column in df.columns:
        name = str(column).replace("\ufeff", "").strip()
        name = re.sub(r"\s+", " ", name)
        name = COLUMN_ALIASES.get(name, name)
        cleaned.append(name)

    # Si un alias cree un doublon (ex. deux variantes de la meme colonne),
    # pandas a deja suffixe l'original ; on ne renomme pas en ecrasant les donnees.
    seen: dict[str, int] = {}
    unique: list[str] = []
    for name in cleaned:
        if name in seen:
            seen[name] += 1
            unique.append(f"{name}.__dup{seen[name]}")
        else:
            seen[name] = 0
            unique.append(name)
    df.columns = unique

    if source is not None:
        LOGGER.debug("Colonnes de %s : %s", source.name, list(df.columns)[:5])
    return df


def find_label_column(df: pd.DataFrame, configured: str = "Label") -> str:
    """Trouve la colonne de label de facon tolerante (casse/espaces)."""
    if configured in df.columns:
        return configured
    normalized = {str(c).strip().lower(): c for c in df.columns}
    for candidate in (configured, "label", "class", "attack", "target"):
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]
    raise KeyError(
        f"Colonne de label introuvable. Colonnes disponibles : {list(df.columns)[:20]}..."
    )


def _capture_day_from_name(name: str) -> str:
    """Extrait le jour de capture du nom de fichier CIC-IDS2017/2018.

    CIC-IDS2017 utilise ``Monday`` ... ``Friday`` ; CSE-CIC-IDS2018 utilise des
    noms ``02-20-2018.csv``. On renvoie une cle de groupe stable dans les deux cas.
    """
    lower = name.lower()
    for day in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"):
        if day in lower:
            return day.capitalize()

    # CSE-CIC-IDS2018 : MM-DD-YYYY
    match = re.search(r"(\d{2})-(\d{2})-(\d{4})", name)
    if match:
        month, day, year = match.groups()
        return f"{year}-{month}-{day}"
    return "Unknown"


def add_capture_metadata(df: pd.DataFrame, source: Path) -> pd.DataFrame:
    df = df.copy()
    df["source_file"] = source.name
    df["capture_day"] = _capture_day_from_name(source.name)
    return df


def stratified_sample(
    df: pd.DataFrame,
    label_column: str,
    n_rows: int | None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Echantillonne en conservant les proportions de classes.

    Si ``n_rows`` est superieur au nombre de lignes, renvoie le dataframe tel quel.
    Les classes tres rares sont conservees (au moins 1 ligne) pour l'audit.
    """
    if n_rows is None or n_rows >= len(df) or n_rows <= 0:
        return df
    if label_column not in df.columns:
        return df.sample(n=n_rows, random_state=random_state)

    counts = df[label_column].value_counts(dropna=False)
    fraction = n_rows / len(df)
    target = {label: max(1, int(round(count * fraction))) for label, count in counts.items()}

    parts = []
    for label, n_take in target.items():
        group = df[df[label_column] == label]
        n_take = min(n_take, len(group))
        parts.append(group.sample(n=n_take, random_state=random_state))
    sampled = pd.concat(parts, axis=0).sample(frac=1.0, random_state=random_state)
    return sampled.reset_index(drop=True)


def read_csv_limited(
    path: str | Path,
    *,
    label_column: str = "Label",
    max_rows: int | None = None,
    random_state: int = 42,
    chunk_size: int = 100_000,
) -> tuple[pd.DataFrame, int]:
    """Lit un gros CSV par chunks avec echantillonnage stratifie a memoire bornee.

    ``max_rows=None`` lit le fichier entier (par chunks) ; sinon on conserve un
    echantillon stratifie reparti sur tout le fichier (et pas seulement sur ses
    premieres lignes, qui seraient biaisees temporellement).
    Retourne ``(dataframe, nombre_total_de_lignes_lues)``.
    """
    path = Path(path)
    frames: list[pd.DataFrame] = []
    rows_read = 0

    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            reader = pd.read_csv(
                path,
                encoding=encoding,
                chunksize=chunk_size,
                on_bad_lines="skip",
            )
        except UnicodeDecodeError:
            continue
        if encoding != "utf-8-sig":
            LOGGER.warning("Fichier %s lu avec l'encodage %s", path.name, encoding)

        # Passe 1 : comptage seul (memoire constante) pour calculer la fraction.
        total = sum(len(chunk) for chunk in pd.read_csv(
            path, encoding=encoding, chunksize=chunk_size, on_bad_lines="skip"
        ))
        rows_read = total
        fraction = (max_rows / total) if (max_rows and total > max_rows) else None

        # Passe 2 : echantillonnage stratifie chunk par chunk, sans garder les chunks complets.
        for index, chunk in enumerate(pd.read_csv(
            path, encoding=encoding, chunksize=chunk_size, on_bad_lines="skip"
        )):
            normalized = normalize_columns(chunk, source=path)
            label_col = find_label_column(normalized, label_column)
            if label_col != label_column:
                normalized = normalized.rename(columns={label_col: label_column})
            if fraction is not None:
                target = max(1, int(round(len(normalized) * fraction)))
                normalized = stratified_sample(
                    normalized, label_column, min(target, len(normalized)), random_state + index
                )
            frames.append(normalized)

        result = pd.concat(frames, axis=0, ignore_index=True, sort=False)
        if max_rows and len(result) > max_rows:
            result = stratified_sample(result, label_column, max_rows, random_state)
        return result, total

    raise UnicodeDecodeError("utf-8", b"", 0, 1, f"Impossible de decoder {path}")


def load_raw_csvs(
    paths: Iterable[str | Path],
    label_column: str = "Label",
    max_rows_per_file: int | None = None,
    sample_rows: int | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Charge et concatene plusieurs CSV, avec echantillonnage par fichier."""
    frames: list[pd.DataFrame] = []
    inventory: list[dict[str, object]] = []

    for path in paths:
        path = Path(path)
        LOGGER.info("Lecture de %s (%s)", path.name, human_bytes(path.stat().st_size))
        df, before = read_csv_limited(
            path,
            label_column=label_column,
            max_rows=max_rows_per_file,
            random_state=random_state,
        )
        df = add_capture_metadata(df, path)

        label_col = find_label_column(df, label_column)
        if label_col != label_column:
            df = df.rename(columns={label_col: label_column})

        inventory.append(
            {
                "file": path.name,
                "size_bytes": path.stat().st_size,
                "rows_read": before,
                "rows_kept": len(df),
                "columns": len(df.columns),
                "capture_day": str(df["capture_day"].iloc[0]) if len(df) else "Unknown",
            }
        )
        frames.append(df)

    if not frames:
        raise FileNotFoundError("Aucun fichier CSV fourni.")

    combined = pd.concat(frames, axis=0, ignore_index=True, sort=False)
    combined = combined.drop(columns=[c for c in combined.columns if c.startswith("Unnamed:")],
                             errors="ignore")

    # Un echantillon global peut etre demande en plus des limites par fichier.
    combined = stratified_sample(combined, label_column, sample_rows, random_state)
    LOGGER.info(
        "Dataset concatene : %s lignes, %s colonnes",
        format_int(len(combined)),
        combined.shape[1],
    )
    return combined, inventory


def coerce_feature_dtypes(df: pd.DataFrame, label_column: str = "Label") -> tuple[pd.DataFrame, dict]:
    """Convertit les features en numerique et journalise les echecs.

    Les colonnes textuelles de metadonnees (IP, timestamp...) sont conservees
    telles quelles ; elles seront exclues de X plus tard.
    """
    df = df.copy()
    report: dict[str, object] = {"non_numeric_columns": [], "coercion_failures": {}}
    for column in df.columns:
        if column in STRING_METADATA_COLUMNS or column == label_column:
            continue
        if pd.api.types.is_numeric_dtype(df[column]):
            continue
        converted = pd.to_numeric(df[column], errors="coerce")
        failures = int(converted.isna().sum() - df[column].isna().sum())
        if failures > 0:
            report["coercion_failures"][column] = failures
        df[column] = converted
        report["non_numeric_columns"].append(column)
    return df, report


def _file_stats(paths: Iterable[Path]) -> list[dict[str, object]]:
    stats = []
    for path in sorted(paths, key=lambda p: p.name):
        stat = path.stat()
        stats.append({"name": path.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    return stats


def build_raw_dataset(
    cfg: Config,
    synthetic: bool = False,
    force: bool = False,
    max_rows_per_file: int | None = None,
    sample_rows: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Construit (ou recharge depuis le cache) le dataset brut combine.

    Retourne ``(dataframe, metadata)``. Le cache est invalide si la liste ou la
    taille des fichiers sources change, ou si les parametres d'echantillonnage
    changent.
    """
    from ids.data.acquire import ensure_synthetic_dataset, find_raw_csvs

    cfg.paths["interim"].mkdir(parents=True, exist_ok=True)
    origin = "SYNTHETIC_DEMO" if synthetic else "CIC_IDS"
    cache_path = cfg.paths["interim"] / f"raw_combined_{origin.lower()}.parquet"
    meta_path = cfg.paths["interim"] / f"raw_combined_{origin.lower()}.meta.json"

    if synthetic:
        source_path = ensure_synthetic_dataset(cfg, force=force)
        source_files = [source_path]
    else:
        source_files = find_raw_csvs(cfg)
        if not source_files:
            raise FileNotFoundError(
                "Aucun CSV trouve dans data/raw/.\n"
                "1) Telechargez CIC-IDS2017 (MachineLearningCSV.zip) et copiez les 8 CSV dans data/raw/ ;\n"
                "2) ou lancez le pipeline de demonstration : python scripts/run_eda.py --synthetic\n"
                "Voir README.md pour les liens officiels."
            )

    params = {
        "max_rows_per_file": max_rows_per_file if max_rows_per_file is not None
        else cfg.get("data.max_rows_per_file"),
        "sample_rows": sample_rows if sample_rows is not None else cfg.get("data.sample_rows"),
        "random_state": cfg.get("project.random_state", 42),
        "label_column": cfg.get("data.label_column", "Label"),
        "origin": origin,
    }

    if cache_path.exists() and meta_path.exists() and not force:
        import json

        with meta_path.open("r", encoding="utf-8") as fh:
            cached_meta = json.load(fh)
        if (
            cached_meta.get("params") == params
            and cached_meta.get("source_stats") == _file_stats(source_files)
        ):
            LOGGER.info("Cache valide, rechargement de %s", cache_path.name)
            df = pd.read_parquet(cache_path)
            return df, cached_meta

    LOGGER.info("Construction du dataset brut (%s)", origin)
    df, inventory = load_raw_csvs(
        source_files,
        label_column=params["label_column"],
        max_rows_per_file=params["max_rows_per_file"],
        sample_rows=params["sample_rows"],
        random_state=params["random_state"],
    )
    df, dtype_report = coerce_feature_dtypes(df, params["label_column"])

    metadata = {
        "origin": origin,
        "warning": (
            "DONNEES SYNTHETIQUES de demonstration : les performances obtenues ne "
            "doivent jamais etre presentees comme des resultats sur CIC-IDS2017."
            if synthetic
            else ""
        ),
        "source_files": [str(p) for p in source_files],
        "source_stats": _file_stats(source_files),
        "inventory": inventory,
        "params": params,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "dtype_report": dtype_report,
        "class_counts": {
            str(k): int(v) for k, v in df[params["label_column"]].value_counts(dropna=False).items()
        },
        "capture_days": {
            str(k): int(v) for k, v in df.get("capture_day", pd.Series(dtype=str)).value_counts().items()
        },
    }

    df.to_parquet(cache_path, index=False, compression="zstd")
    save_json(metadata, meta_path)
    metadata["cache_path"] = str(cache_path)
    LOGGER.info(
        "Dataset mis en cache : %s (%s lignes)", cache_path.name, format_int(len(df))
    )

    if synthetic:
        LOGGER.warning(
            "ATTENTION : dataset SYNTHETIQUE de demonstration. "
            "Placez les CSV CIC-IDS2017 dans data/raw/ pour des resultats reels."
        )
    return df, metadata


def load_cached_raw(cfg: Config, origin: str = "CIC_IDS") -> pd.DataFrame:
    """Recharge le cache brut s'il existe."""
    path = cfg.paths["interim"] / f"raw_combined_{origin.lower()}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Cache absent : {path}. Lancez build_raw_dataset d'abord.")
    return pd.read_parquet(path)
