"""Inference de production (etape 7).

Ce module charge les artefacts produits par les etapes 2 a 5 et applique
**exactement** le meme pretraitement qu'a l'entrainement :

1. normalisation des noms de colonnes CIC (alias CSE-CIC-IDS2018) ;
2. verification du schema : toutes les variables retenues doivent etre presentes ;
3. conversion numerique, ``inf`` -> ``NaN`` (imputes comme a l'entrainement) ;
4. ``preprocessor.joblib`` (imputation + log1p signe + scaling) ;
5. ``model.joblib`` puis alignement des probabilites sur les identifiants de
   classe ;
6. application du **seuil de fonctionnement** choisi a l'etape 5 (FPR cible),
   et non du simple ``argmax``.

Pourquoi un seuil separe de l'argmax ?
--------------------------------------
Un flux peut etre predit ``Normal`` par argmax (60 % Normal, 30 % DoS, 10 % Bot)
tout en portant 40 % de probabilite d'attaque. En mode IDS, on veut alerter et
nommer la famille d'attaque la plus probable, pas afficher ``Normal``. Le champ
``alert_family`` porte cette decision ; ``predicted_family`` reste l'argmax
multiclasses, utile pour les metriques.

Le module ne reajuste jamais le preprocesseur ni le modele : il est concu pour
tourner sur un capteur, sans ecriture dans les artefacts.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ids.config import Config
from ids.data.load import normalize_columns
from ids.utils import load_json

LOGGER = logging.getLogger(__name__)

DEFAULT_CONTEXT_COLUMNS = (
    "Source IP",
    "Destination IP",
    "Source Port",
    "Destination Port",
    "Timestamp",
    "capture_day",
    "source_file",
)


class DeploymentError(RuntimeError):
    """Erreur de chargement des artefacts de deploiement."""


class SchemaError(ValueError):
    """Le flux d'entree ne contient pas les variables attendues par le modele."""


def align_probabilities(model: Any, X: np.ndarray, n_classes: int) -> np.ndarray:
    """Aligne les colonnes de probabilite sur les identifiants ``0..n-1``.

    Copie volontairement locale de la fonction d'evaluation : le service
    d'inference ne doit pas importer matplotlib/seaborn.
    """
    raw = np.asarray(model.predict_proba(X), dtype=np.float64)
    aligned = np.zeros((len(X), n_classes), dtype=np.float64)
    classes = np.asarray(getattr(model, "classes_", np.arange(raw.shape[1])))
    for column, cls in enumerate(classes):
        cls_id = int(cls)
        if 0 <= cls_id < n_classes:
            aligned[:, cls_id] = raw[:, column]
    return aligned


@dataclass
class ScoringMetadata:
    """Traçabilite de la decision : modele, seuil, variables, classes."""

    model_name: str
    threshold: float
    features: list[str]
    classes: list[str]
    normal_id: int
    dataset_origin: str
    target_fpr: float | None = None
    n_input_features: int = 0
    versions: dict[str, Any] = field(default_factory=dict)

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "threshold": self.threshold,
            "n_features": len(self.features),
            "n_input_features": self.n_input_features or len(self.features),
            "n_classes": len(self.classes),
            "classes": list(self.classes),
            "normal_id": self.normal_id,
            "dataset_origin": self.dataset_origin,
            "target_fpr": self.target_fpr,
            "versions": dict(self.versions),
        }


@dataclass
class ScoringResult:
    """Predictions enrichies et metadonnees de l'execution."""

    predictions: pd.DataFrame
    metadata: ScoringMetadata
    latency_ms_per_flow: float
    n_rows: int
    n_alerts: int

    @property
    def alerts(self) -> pd.DataFrame:
        return self.predictions[self.predictions["is_alert"]].reset_index(drop=True)

    def summary(self) -> dict[str, Any]:
        return {
            **self.metadata.as_dict(),
            "n_rows": int(self.n_rows),
            "n_alerts": int(self.n_alerts),
            "alert_rate": float(self.n_alerts / self.n_rows) if self.n_rows else 0.0,
            "latency_ms_per_flow": float(self.latency_ms_per_flow),
            "flows_per_second": float(1000.0 / self.latency_ms_per_flow)
            if self.latency_ms_per_flow > 0
            else float("nan"),
        }


class FlowScorer:
    """Score des flux CIC avec le modele et le preprocesseur sauvegardes."""

    def __init__(
        self,
        *,
        model: Any,
        preprocessor: Any,
        features: list[str],
        classes: list[str],
        normal_id: int = 0,
        threshold: float = 0.5,
        model_name: str = "model",
        dataset_origin: str = "unknown",
        target_fpr: float | None = None,
        versions: dict[str, Any] | None = None,
        context_columns: tuple[str, ...] = DEFAULT_CONTEXT_COLUMNS,
        input_features: list[str] | None = None,
    ) -> None:
        if not features:
            raise DeploymentError("Aucune variable fournie au scorer.")
        if not classes:
            raise DeploymentError("Aucune classe fournie au scorer.")
        if not 0 <= normal_id < len(classes):
            raise DeploymentError(f"normal_id={normal_id} hors de [0, {len(classes) - 1}]")
        if not 0.0 < threshold <= 1.0:
            raise DeploymentError(f"Seuil invalide : {threshold!r} (attendu dans ]0, 1]).")

        self.model = model
        self.preprocessor = preprocessor
        self.features = list(features)
        self.input_features = list(input_features or features)
        unknown = [feature for feature in self.features if feature not in self.input_features]
        if unknown:
            raise DeploymentError(
                "Variables du modele absentes de l'entree du preprocesseur : "
                + ", ".join(unknown[:10])
            )
        self.classes = list(classes)
        self.normal_id = int(normal_id)
        self.threshold = float(threshold)
        self.model_name = model_name
        self.dataset_origin = dataset_origin
        self.target_fpr = target_fpr
        self.versions = dict(versions or {})
        self.context_columns = tuple(context_columns)
        self._warned_extra: set[str] = set()

    # ------------------------------------------------------------- chargement
    @classmethod
    def from_artifacts(
        cls,
        cfg: Config,
        *,
        artifacts_dir: str | Path | None = None,
        threshold: float | None = None,
        model_path: str | Path | None = None,
    ) -> FlowScorer:
        """Charge modele, preprocesseur, mapping et seuil depuis les artefacts."""
        artifacts = Path(artifacts_dir) if artifacts_dir else cfg.paths["artifacts"]
        model_file = Path(model_path) if model_path else artifacts / "model.joblib"
        pre_file = artifacts / "preprocessor.joblib"
        mapping_file = artifacts / "label_mapping.json"
        features_file = artifacts / "feature_columns.json"
        params_file = artifacts / "best_params.json"

        missing = [
            str(path)
            for path in (model_file, pre_file, mapping_file, features_file)
            if not path.exists()
        ]
        if missing:
            raise DeploymentError(
                "Artefacts de deploiement manquants :\n- "
                + "\n- ".join(missing)
                + "\nLancez les etapes 2 a 5 avant l'inference."
            )

        model = joblib.load(model_file)
        preprocessor = joblib.load(pre_file)
        mapping = load_json(mapping_file)
        feature_meta = load_json(features_file)
        params = load_json(params_file) if params_file.exists() else {}

        classes = list(mapping.get("classes", []))
        input_features = list(feature_meta.get("features", []))
        model_features = list(params.get("features") or input_features)
        normal_id = int(mapping.get("normal_class_id", 0))

        model_name = str(params.get("best_model", model.__class__.__name__.lower()))
        dataset_origin = str(params.get("dataset_origin", "unknown"))

        eval_path = cfg.paths["models"] / "evaluation_summary.json"
        evaluation = load_json(eval_path) if eval_path.exists() else {}
        target_fpr = None
        operating_point = evaluation.get("operating_point") or {}
        chosen = threshold
        if chosen is None:
            configured = cfg.get("deployment.threshold")
            chosen = configured if configured is not None else operating_point.get("threshold")
        if chosen is None:
            LOGGER.warning(
                "Aucun seuil dans les artefacts ni la configuration : 0.5 par defaut. "
                "Relancez l'etape 5 ou renseignez deployment.threshold."
            )
            chosen = 0.5
        else:
            target_fpr = operating_point.get("target")

        context = cfg.get("deployment.context_columns") or DEFAULT_CONTEXT_COLUMNS
        return cls(
            model=model,
            preprocessor=preprocessor,
            features=model_features,
            input_features=input_features,
            classes=classes,
            normal_id=normal_id,
            threshold=float(chosen),
            model_name=model_name,
            dataset_origin=dataset_origin,
            target_fpr=float(target_fpr) if target_fpr is not None else None,
            versions=dict(evaluation.get("versions") or params.get("versions") or {}),
            context_columns=tuple(context),
        )

    # --------------------------------------------------------------- scoring
    def _prepare_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        if frame is None or len(frame) == 0:
            raise SchemaError("Aucun flux a scorer (DataFrame vide).")

        normalized = normalize_columns(frame)
        if normalized.columns.duplicated().any():
            duplicates = normalized.columns[normalized.columns.duplicated()].tolist()
            raise SchemaError(f"Colonnes dupliquees apres normalisation : {duplicates}")

        missing = [feature for feature in self.input_features if feature not in normalized.columns]
        if missing:
            preview = ", ".join(missing[:10])
            raise SchemaError(
                f"{len(missing)} variable(s) manquante(s) : {preview}"
                + (" ..." if len(missing) > 10 else "")
                + ". Le flux doit provenir de CICFlowMeter avec le meme schema que "
                "feature_columns.json."
            )

        extra = [column for column in normalized.columns if column not in self.input_features]
        unseen = extra[:10]
        key = tuple(unseen)
        if key and key not in self._warned_extra:
            self._warned_extra.add(key)
            LOGGER.info(
                "%d colonne(s) ignoree(s) par le modele (contexte ou supplement) : %s",
                len(extra),
                ", ".join(unseen) + (" ..." if len(extra) > 10 else ""),
            )

        values = normalized[self.input_features].apply(pd.to_numeric, errors="coerce")
        values = values.replace([np.inf, -np.inf], np.nan)
        return values

    def score_frame(self, frame: pd.DataFrame) -> ScoringResult:
        """Score un lot de flux et retourne predictions + metadonnees."""
        values = self._prepare_features(frame)
        n_rows = len(values)

        start = time.perf_counter()
        transformed = self.preprocessor.transform(values)
        if self.features != self.input_features:
            # Le preprocesseur est ajuste sur toutes les variables (74) puis la
            # selection (44) est appliquee : on reprend les colonnes du modele.
            position = {name: index for index, name in enumerate(self.input_features)}
            transformed = np.asarray(transformed)[
                :, [position[name] for name in self.features]
            ]
        proba = align_probabilities(self.model, transformed, len(self.classes))
        elapsed = time.perf_counter() - start

        predicted_id = proba.argmax(axis=1)
        confidence = proba.max(axis=1)

        attack_ids = [index for index in range(len(self.classes)) if index != self.normal_id]
        attack_proba = proba[:, attack_ids].sum(axis=1) if attack_ids else np.zeros(n_rows)
        best_attack = (
            np.asarray(attack_ids, dtype=int)[proba[:, attack_ids].argmax(axis=1)]
            if attack_ids
            else np.full(n_rows, self.normal_id, dtype=int)
        )
        is_alert = attack_proba >= self.threshold

        predictions = pd.DataFrame(
            {
                "predicted_class_id": predicted_id.astype(int),
                "predicted_family": [self.classes[i] for i in predicted_id],
                "confidence": confidence.astype(float),
                "attack_probability": attack_proba.astype(float),
                "is_alert": is_alert.astype(bool),
                "alert_family": [
                    self.classes[best_attack[i]] if is_alert[i] else self.classes[self.normal_id]
                    for i in range(n_rows)
                ],
            }
        )
        for index, name in enumerate(self.classes):
            predictions[f"prob_{name}"] = proba[:, index]

        # Colonnes de contexte utiles au SIEM (IP, port, horodatage),
        # uniquement si elles existent et sans jamais entrer dans le modele.
        normalized = normalize_columns(frame).reset_index(drop=True)
        predictions.reset_index(drop=True, inplace=True)
        for column in self.context_columns:
            if column in normalized.columns:
                predictions[column] = normalized[column].to_numpy()

        return ScoringResult(
            predictions=predictions,
            metadata=ScoringMetadata(
                model_name=self.model_name,
                threshold=self.threshold,
                features=list(self.features),
                classes=list(self.classes),
                normal_id=self.normal_id,
                dataset_origin=self.dataset_origin,
                target_fpr=self.target_fpr,
                n_input_features=len(self.input_features),
                versions=dict(self.versions),
            ),
            latency_ms_per_flow=1000.0 * elapsed / max(n_rows, 1),
            n_rows=n_rows,
            n_alerts=int(is_alert.sum()),
        )

    def score_records(self, records: list[dict[str, Any]]) -> ScoringResult:
        """Score des flux unitaires (mode temps reel, file d'attente)."""
        if not records:
            raise SchemaError("Aucun flux a scorer (liste vide).")
        return self.score_frame(pd.DataFrame.from_records(records))

    def score_one(self, record: dict[str, Any]) -> dict[str, Any]:
        """Score un flux et retourne un dictionnaire serialisable."""
        result = self.score_records([record])
        row = result.predictions.iloc[0].to_dict()
        row["model_name"] = result.metadata.model_name
        row["threshold"] = result.metadata.threshold
        return row
