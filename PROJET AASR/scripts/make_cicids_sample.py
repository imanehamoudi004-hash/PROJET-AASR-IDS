"""Extrait un echantillon reel neutre tracable depuis les CSV reels CIC-IDS2017.

Usage
-----
    .venv\\Scripts\\python.exe scripts\\make_cicids_sample.py --n 200 --per-file 10000

L'echantillon est echantillonne de facon stratifiee sur les 8 fichiers officiels
de MachineLearningCSV.zip, avec conservation de ``source_file``, ``capture_day``
et ``_row_id`` (numero de ligne 1-based dans le CSV source). Un fichier
``data/samples/cicids_sample.meta.json`` consigne les SHA-256 des fichiers sources,
les parametres de tirage et les colonnes exportees.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from ids.config import load_config
from ids.data.acquire import find_raw_csvs
from ids.data.load import (
    add_capture_metadata,
    find_label_column,
    normalize_columns,
    stratified_sample,
)
from ids.labels import to_family_series
from ids.utils import load_json


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_limited_with_row_id(
    path: Path,
    *,
    label_column: str,
    max_rows: int | None,
    random_state: int,
    chunk_size: int = 100_000,
) -> tuple[pd.DataFrame, int]:
    """Lit un CSV par chunks avec echantillonnage stratifie et _row_id d'origine."""
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            total = sum(
                len(chunk)
                for chunk in pd.read_csv(
                    path, encoding=encoding, chunksize=chunk_size, on_bad_lines="skip"
                )
            )
            fraction = (max_rows / total) if (max_rows and total > max_rows) else None
            frames: list[pd.DataFrame] = []
            offset = 0
            for index, chunk in enumerate(
                pd.read_csv(path, encoding=encoding, chunksize=chunk_size, on_bad_lines="skip")
            ):
                chunk = normalize_columns(chunk, source=path)
                label_col = find_label_column(chunk, label_column)
                if label_col != label_column:
                    chunk = chunk.rename(columns={label_col: label_column})
                chunk["_row_id"] = range(offset + 1, offset + len(chunk) + 1)
                offset += len(chunk)
                if fraction is not None:
                    target = max(1, int(round(len(chunk) * fraction)))
                    chunk = stratified_sample(
                        chunk, label_column, min(target, len(chunk)), random_state + index
                    )
                frames.append(chunk)
            result = pd.concat(frames, axis=0, ignore_index=True, sort=False)
            if max_rows and len(result) > max_rows:
                result = stratified_sample(result, label_column, max_rows, random_state)
            return result, total
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8", b"", 0, 1, f"Impossible de decoder {path}")


def exact_stratified_sample(
    df: pd.DataFrame, label_column: str, n_rows: int, random_state: int
) -> pd.DataFrame:
    """Echantillonnage stratifie rendant exactement ``n_rows`` lignes."""
    counts = df[label_column].value_counts()
    quotas = {label: int(min(int(count), n_rows * count / len(df))) for label, count in counts.items()}
    remainders = sorted(
        ((n_rows * count / len(df)) - quotas[label], label)
        for label, count in counts.items()
    )
    remaining = n_rows - sum(quotas.values())
    for _, label in reversed(remainders):
        if remaining <= 0:
            break
        if quotas[label] < counts[label]:
            quotas[label] += 1
            remaining -= 1
    parts = [
        df[df[label_column] == label].sample(n=n_take, random_state=random_state)
        for label, n_take in quotas.items()
        if n_take > 0
    ]
    return pd.concat(parts, axis=0).sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=None, help="CSV source unique (defaut : tous les CSV de data.raw_dir)")
    parser.add_argument("--n", type=int, default=200, help="Nombre de flux de l'echantillon final")
    parser.add_argument("--per-file", type=int, default=10000, help="Plafond stratifie par fichier source")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/samples/cicids_sample.csv")
    args = parser.parse_args()

    cfg = load_config()
    features = list(load_json(cfg.paths["artifacts"] / "feature_columns.json")["features"])
    context = list(cfg.get("deployment.context_columns") or [])
    label_column = cfg.get("data.label_column", "Label")

    paths = [Path(args.input)] if args.input else find_raw_csvs(cfg)
    if not paths:
        raise SystemExit("Aucun CSV brut trouve (verifier data.raw_dir dans configs/config.yaml).")

    frames: list[pd.DataFrame] = []
    provenance: list[dict[str, object]] = []
    for path in paths:
        frame, total_rows = read_limited_with_row_id(
            path, label_column=label_column, max_rows=args.per_file, random_state=args.seed
        )
        frame = add_capture_metadata(frame, path)
        frames.append(frame)
        provenance.append(
            {
                "file": path.name,
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
                "total_rows": total_rows,
                "sampled_rows": len(frame),
                "capture_day": str(frame["capture_day"].iloc[0]) if len(frame) else "Unknown",
            }
        )

    combined = pd.concat(frames, axis=0, ignore_index=True, sort=False)
    missing = [c for c in features if c not in combined.columns]
    if missing:
        raise SystemExit(f"Colonnes manquantes dans les CSV sources : {missing[:10]}")

    sample = exact_stratified_sample(combined, label_column, args.n, args.seed)
    sample["label_family"] = to_family_series(
        sample[label_column],
        cfg.get("labels.family_map", {}),
        cfg.get("labels.normal_labels", ["BENIGN"]),
        unknown_policy=cfg.get("data.unknown_label_policy", "other"),
    )
    keep = list(dict.fromkeys([
        *features,
        label_column,
        "label_family",
        "source_file",
        "capture_day",
        "_row_id",
        *context,
    ]))
    sample = sample[[c for c in keep if c in sample.columns]]

    out = (ROOT / args.output).resolve() if not Path(args.output).is_absolute() else Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out, index=False, encoding="utf-8")

    meta_path = out.with_suffix(".meta.json")
    meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "origin": "CIC_IDS",
        "source": "CIC-IDS2017 MachineLearningCSV.zip",
        "n_rows": int(len(sample)),
        "n_columns": int(sample.shape[1]),
        "n_features": len(features),
        "seed": args.seed,
        "per_file": args.per_file,
        "features": features,
        "columns": list(sample.columns),
        "label_counts": {str(k): int(v) for k, v in sample[label_column].value_counts().items()},
        "source_files": provenance,
        "sample_sha256": sha256_file(out),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(sample)} flux x {sample.shape[1]} colonnes -> {out}")
    print(f"Provenance -> {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
