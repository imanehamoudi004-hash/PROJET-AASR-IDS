"""Pretraitement : imputation, transformation log, standardisation.

Principes
---------
- Le preprocesseur est ajuste **uniquement sur le train** puis applique a
  validation et test. C'est la regle d'or contre la fuite de normalisation.
- Les valeurs infinies ont deja ete converties en NaN lors du nettoyage ; elles
  sont imputees par la mediane du train.
- ``log1p`` signe reduit l'asymetrie extreme des variables reseau (debITs,
  durees, IAT) sans perdre les zeros ni les valeurs negatives.
- Le scaler est configurable (robust par defaut, car les distributions CIC ont
  des queues tres lourdes).
- Les splits bruts (non normalises) sont conserves pour SHAP et l'analyse des
  faux positifs.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from ids.config import Config
from ids.data.clean import infer_feature_columns
from ids.features.split import (
    SplitResult,
    assert_disjoint_features,
    split_dataset,
)
from ids.models.imbalance import (
    balanced_class_weights,
    imbalance_summary,
    materialize_resampled_train,
)
from ids.utils import save_json

LOGGER = logging.getLogger(__name__)


class SignedLog1pTransformer(BaseEstimator, TransformerMixin):
    """Applique ``sign(x) * log1p(|x|)`` element par element.

    Transformation monotone, definie pour les valeurs negatives, qui compresse
    les ordres de grandeur sans introduire de NaN.
    """

    def __init__(self, copy: bool = True):
        self.copy = copy

    def fit(self, X, y=None):  # noqa: N803 - convention sklearn
        return self

    def transform(self, X):  # noqa: N803
        values = np.asarray(X, dtype=np.float64)
        transformed = np.sign(values) * np.log1p(np.abs(values))
        return transformed.copy() if self.copy else transformed

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object) if input_features is not None else None


def build_preprocessor(cfg: Config, feature_names: list[str] | None = None) -> Pipeline:
    """Construit le pipeline imputation -> log1p -> scaling."""
    scaler_name = cfg.get("preprocessing.scaler", "robust").lower()
    scalers = {
        "standard": StandardScaler(),
        "robust": RobustScaler(quantile_range=(5.0, 95.0)),
        "minmax": MinMaxScaler(),
    }
    if scaler_name not in scalers:
        raise ValueError(
            f"Scaler inconnu : {scaler_name!r}. Choix : {sorted(scalers)}"
        )

    steps: list[tuple[str, Any]] = [
        (
            "imputer",
            SimpleImputer(
                strategy=cfg.get("data.impute_strategy", "median"),
                keep_empty_features=True,
            ),
        )
    ]
    if cfg.get("preprocessing.log1p", True):
        steps.append(("log1p", SignedLog1pTransformer()))
    steps.append(("scaler", scalers[scaler_name]))
    return Pipeline(steps)


def _transform_frame(
    preprocessor: Pipeline,
    frame: pd.DataFrame,
    features: list[str],
    classes: list[str],
    mapping: dict[str, int],
    clip_scaled: float | None = None,
) -> pd.DataFrame:
    values = preprocessor.transform(frame[features])
    if clip_scaled is not None:
        values = np.clip(values, -clip_scaled, clip_scaled)
    scaled = pd.DataFrame(values, columns=features, index=frame.index)
    scaled["_row_id"] = frame["_row_id"].to_numpy() if "_row_id" in frame else np.arange(len(frame))
    scaled["label_id"] = frame["label_family"].astype(str).map(mapping).astype(int).to_numpy()
    scaled["label_family"] = frame["label_family"].astype(str).to_numpy()
    scaled["Label"] = frame["Label"].astype(str).to_numpy()
    for metadata in ("source_file", "capture_day"):
        if metadata in frame.columns:
            scaled[metadata] = frame[metadata].astype(str).to_numpy()
    return scaled.reset_index(drop=True)


def _save_splits(
    processed_dir: Path,
    result: SplitResult,
    preprocessor: Pipeline,
    features: list[str],
    classes: list[str],
    mapping: dict[str, int],
    cfg: Config,
) -> dict[str, pd.DataFrame]:
    processed_dir.mkdir(parents=True, exist_ok=True)
    clip_scaled = cfg.get("preprocessing.clip_scaled")
    output: dict[str, pd.DataFrame] = {}
    for name, frame in (("train", result.train), ("val", result.val), ("test", result.test)):
        if len(frame) == 0:
            LOGGER.warning("Split %s vide : fichier non ecrit.", name)
            continue
        scaled = _transform_frame(
            preprocessor, frame, features, classes, mapping, clip_scaled=clip_scaled
        )
        scaled.to_parquet(processed_dir / f"{name}.parquet", index=False, compression="zstd")
        output[name] = scaled

        if cfg.get("preprocessing.save_raw_splits", True):
            raw = frame.copy()
            raw.to_parquet(processed_dir / f"{name}_raw.parquet", index=False, compression="zstd")

    # Tableau de synthese des effectifs.
    rows = []
    for name, frame in (("train", result.train), ("val", result.val), ("test", result.test)):
        counts = frame["label_family"].astype(str).value_counts()
        for cls in classes:
            rows.append(
                {
                    "split": name,
                    "family": cls,
                    "count": int(counts.get(cls, 0)),
                    "percentage": 100 * counts.get(cls, 0) / max(len(frame), 1),
                }
            )
    pd.DataFrame(rows).to_csv(processed_dir / "class_distribution_splits.csv", index=False)
    return output


def prepare_datasets(
    cfg: Config,
    df: pd.DataFrame,
    cleaning_report: dict[str, Any],
    dataset_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Nettoie, decoupe, ajuste le preprocesseur et sauvegarde tous les artefacts.

    Retourne un dictionnaire contenant les chemins, le rapport de split, le
    mapping des classes et les DataFrames transformes.
    """
    if "_row_id" not in df.columns:
        df = df.copy()
        df["_row_id"] = np.arange(len(df))

    features = cleaning_report.get("final", {}).get("features") or infer_feature_columns(df, cfg)
    if not features:
        raise ValueError("Aucune feature disponible pour le pretraitement.")

    LOGGER.info("Split des donnees (%d features)", len(features))
    result = split_dataset(df, features, cfg)
    assert_disjoint_features(result.train, result.val, result.test, features)

    # Mapping stable : Normal = 0, puis les familles par ordre alphabetique.
    # On inclut toutes les classes du dataset, meme si le split groupe en a
    # retire certaines du train, pour ne jamais produire de label NaN.
    all_classes = sorted(df["label_family"].astype(str).unique())
    classes = sorted(all_classes, key=lambda c: (0 if c == "Normal" else 1, c))
    mapping = {label: idx for idx, label in enumerate(classes)}

    LOGGER.info("Ajustement du preprocesseur sur le train uniquement")
    preprocessor = build_preprocessor(cfg, features)
    preprocessor.fit(result.train[features])
    LOGGER.info("Pipeline : %s", " -> ".join(preprocessor.named_steps))

    processed = cfg.paths["processed"]
    saved = _save_splits(
        processed, result, preprocessor, features, classes, mapping, cfg
    )

    # ------------------------------------------------------------- artefacts
    artifacts = cfg.paths["artifacts"]
    artifacts.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, artifacts / "preprocessor.joblib")
    save_json(
        {
            "classes": classes,
            "mapping": mapping,
            "inverse_mapping": {str(v): k for k, v in mapping.items()},
            "normal_class_id": mapping.get("Normal", 0),
        },
        artifacts / "label_mapping.json",
    )
    save_json(
        {
            "features": features,
            "n_features": len(features),
            "scaler": cfg.get("preprocessing.scaler"),
            "log1p": cfg.get("preprocessing.log1p"),
            "impute_strategy": cfg.get("data.impute_strategy"),
        },
        artifacts / "feature_columns.json",
    )
    save_json(result.report, processed / "split_report.json")

    y_train = result.train["label_family"].astype(str).map(mapping).to_numpy()
    weights = balanced_class_weights(y_train)
    imbalance = imbalance_summary(y_train, classes)
    imbalance["strategy"] = cfg.get("imbalance.strategy", "class_weight")
    imbalance["class_weights"] = {classes[k]: v for k, v in weights.items()}
    imbalance["note"] = (
        "Les poids sont calcules sur le train uniquement. SMOTE/undersampling, "
        "s'il est active, doit etre applique dans chaque fold de validation "
        "croisee (voir ids.models.imbalance.make_resampler)."
    )
    save_json(imbalance, processed / "imbalance_report.json")

    resampled_report: dict[str, Any] | None = None
    if cfg.get("imbalance.materialize_train", False) and saved.get("train") is not None:
        LOGGER.info("Materialisation d'un train re-echantillonne (demonstration)")
        resampled, resampled_report = materialize_resampled_train(
            saved["train"], features, label_col="label_id", cfg=cfg
        )
        resampled.to_parquet(
            processed / "train_resampled.parquet", index=False, compression="zstd"
        )
        save_json(resampled_report, processed / "resampled_train_report.json")

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "origin": (dataset_metadata or {}).get("origin", "unknown"),
            "warning": (dataset_metadata or {}).get("warning", ""),
            "rows": int(len(df)),
        },
        "features": len(features),
        "classes": classes,
        "split": result.report,
        "imbalance": imbalance,
        "resampled_train": resampled_report,
        "artifacts": {
            "preprocessor": str(artifacts / "preprocessor.joblib"),
            "label_mapping": str(artifacts / "label_mapping.json"),
            "feature_columns": str(artifacts / "feature_columns.json"),
        },
    }
    save_json(metadata, processed / "prepare_metadata.json")

    LOGGER.info(
        "Pretraitement termine : %d features, %d classes, artefacts dans %s",
        len(features),
        len(classes),
        artifacts,
    )
    return {
        "features": features,
        "classes": classes,
        "mapping": mapping,
        "splits": saved,
        "split_result": result,
        "preprocessor": preprocessor,
        "weights": weights,
        "imbalance": imbalance,
        "paths": {
            "processed": processed,
            "artifacts": artifacts,
            "train": processed / "train.parquet",
            "val": processed / "val.parquet",
            "test": processed / "test.parquet",
        },
    }


def load_prepared(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Recharge les splits transformes et les metadonnees."""
    import json

    processed = cfg.paths["processed"]
    frames = {}
    for name in ("train", "val", "test"):
        path = processed / f"{name}.parquet"
        if path.exists():
            frames[name] = pd.read_parquet(path)
    if "train" not in frames:
        raise FileNotFoundError(
            f"Aucun split prepare dans {processed}. Lancez scripts/run_preprocess.py."
        )
    with (processed / "prepare_metadata.json").open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    return frames.get("train"), frames.get("val"), frames.get("test"), metadata
