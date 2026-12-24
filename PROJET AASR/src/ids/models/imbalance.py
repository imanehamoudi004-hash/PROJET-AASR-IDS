"""Strategies de gestion du desequilibre, sans fuite train/test.

Trois familles de methodes sont supportees :

1. ``class_weight`` : ponderation des classes dans la fonction de cout. Aucune
   donnee synthetique, aucun risque de fuite, cout d'apprentissage inchange.
   C'est le choix par defaut, recommande pour un IDS.
2. ``smote`` : sur-echantillonnage synthetique des classes minoritaires. Doit
   etre applique **uniquement dans chaque fold d'entrainement**, jamais sur le
   jeu de validation/test. Un pipeline imblearn garantit cette isolation.
3. ``undersample`` : sous-echantillonnage de la classe majoritaire, utile si le
   cout d'inference ou la taille memoire prime.

``both`` combine SMOTE puis undersampling.

Le module expose aussi ``materialize_resampled_train`` pour la demonstration
pedagogique en EDA. En production, on prefere ``make_resampler`` integre au
pipeline de validation croisee (etape 4).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from ids.config import Config

LOGGER = logging.getLogger(__name__)


def balanced_class_weights(y: np.ndarray | pd.Series) -> dict[int, float]:
    """Poids 'balanced' : n_samples / (n_classes * effectif_classe)."""
    y_array = np.asarray(y)
    classes = np.unique(y_array)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_array)
    return {int(cls): float(weight) for cls, weight in zip(classes, weights, strict=False)}


def imbalance_summary(
    y: np.ndarray | pd.Series,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    y_series = pd.Series(np.asarray(y))
    counts = y_series.value_counts().sort_index()
    names = class_names or [str(i) for i in counts.index]

    def name_for(cls: int) -> str:
        try:
            return names[int(cls)]
        except (IndexError, ValueError):
            return str(cls)

    weights = balanced_class_weights(y_series)
    majority = int(counts.max())
    minority = int(counts.min())
    return {
        "counts": {name_for(cls): int(count) for cls, count in counts.items()},
        "minority_class": name_for(int(counts.idxmin())),
        "majority_class": name_for(int(counts.idxmax())),
        "imbalance_ratio": float(majority / max(minority, 1)),
        "class_weights": {name_for(cls): weight for cls, weight in weights.items()},
        "n_samples": int(len(y_series)),
    }


def build_smote_strategy(
    y: np.ndarray | pd.Series,
    target_ratio: float = 0.15,
    min_target: int = 500,
) -> dict[int, int]:
    """Construit une cible SMOTE raisonnable par classe minoritaire.

    Sur CIC-IDS2017, demander a SMOTE d'egaliser toutes les classes avec BENIGN
    creerait des centaines de milliers de flux synthetiques (et un temps
    d'entrainement prohibitif). On vise ici ``target_ratio`` x l'effectif de la
    classe majoritaire, avec un plancher ``min_target``.
    """
    counts = pd.Series(np.asarray(y)).value_counts()
    majority = int(counts.max())
    target = max(int(majority * target_ratio), min_target)
    strategy = {
        int(cls): int(target)
        for cls, count in counts.items()
        if int(count) < target
    }
    return strategy


def build_undersample_strategy(
    y: np.ndarray | pd.Series,
    majority_ratio: float = 0.25,
) -> dict[int, int]:
    """Reduit la classe majoritaire a ``majority_ratio`` x son effectif."""
    counts = pd.Series(np.asarray(y)).value_counts()
    majority_cls = int(counts.idxmax())
    target = max(int(counts[majority_cls] * majority_ratio), int(counts.min()))
    return {majority_cls: target}


def make_resampler(
    y: np.ndarray | pd.Series,
    cfg: Config,
    strategy: str | None = None,
) -> Any | None:
    """Retourne un resampler imblearn pret a entrer dans un pipeline.

    ``None`` signifie : pas de resampling (utiliser ``class_weight`` a la place).

    Les imports ``imblearn`` sont volontairement paresseux : ce module est
    importe transitivement par ``features.preprocess`` (donc au chargement du
    preprocesseur en inference), et l'interface n'a pas besoin de SMOTE.
    """
    strategy = strategy or cfg.get("imbalance.strategy", "class_weight")
    seed = cfg.get("project.random_state", 42)
    if strategy in ("none", "class_weight", None):
        return None

    if strategy in ("smote", "both"):
        from imblearn.over_sampling import SMOTE

        counts = pd.Series(np.asarray(y)).value_counts()
        min_count = int(counts.min())
        k_neighbors = int(cfg.get("imbalance.smote_k_neighbors", 5))
        k_neighbors = max(1, min(k_neighbors, min_count - 1))
        if min_count < 2:
            LOGGER.warning("SMOTE desactive : une classe a moins de 2 echantillons.")
            return None
        smote = SMOTE(
            sampling_strategy=build_smote_strategy(
                y,
                target_ratio=float(cfg.get("imbalance.smote_target_ratio", 0.15)),
                min_target=int(cfg.get("imbalance.smote_min_target", 500)),
            ),
            k_neighbors=k_neighbors,
            random_state=seed,
        )
        if strategy == "smote":
            return smote
        from imblearn.pipeline import Pipeline as ImbPipeline
        from imblearn.under_sampling import RandomUnderSampler

        under = RandomUnderSampler(
            sampling_strategy=build_undersample_strategy(
                y, float(cfg.get("imbalance.undersample_ratio", 0.25))
            ),
            random_state=seed,
        )
        return ImbPipeline([("smote", smote), ("undersample", under)])

    if strategy == "undersample":
        from imblearn.under_sampling import RandomUnderSampler

        return RandomUnderSampler(
            sampling_strategy=build_undersample_strategy(
                y, float(cfg.get("imbalance.undersample_ratio", 0.25))
            ),
            random_state=seed,
        )

    raise ValueError(f"Strategie de desequilibre inconnue : {strategy!r}")


def resample_arrays(
    X: np.ndarray,
    y: np.ndarray,
    cfg: Config,
    strategy: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Applique le resampler a des tableaux (deja normalises)."""
    sampler = make_resampler(y, cfg, strategy)
    if sampler is None:
        return X, y, {"applied": False, "strategy": strategy or cfg.get("imbalance.strategy")}
    X_res, y_res = sampler.fit_resample(X, y)
    return X_res, y_res, {
        "applied": True,
        "strategy": strategy or cfg.get("imbalance.strategy"),
        "before": int(len(y)),
        "after": int(len(y_res)),
        "counts_before": {str(k): int(v) for k, v in pd.Series(y).value_counts().items()},
        "counts_after": {str(k): int(v) for k, v in pd.Series(y_res).value_counts().items()},
    }


def materialize_resampled_train(
    df_train: pd.DataFrame,
    features: list[str],
    label_col: str = "label_id",
    cfg: Config | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cree un train re-echantillonne pour inspection (jamais pour le test)."""
    if cfg is None:
        raise ValueError("cfg est requis")
    X = df_train[features].to_numpy(dtype=np.float32)
    y = df_train[label_col].to_numpy()
    X_res, y_res, report = resample_arrays(X, y, cfg)
    resampled = pd.DataFrame(X_res, columns=features)
    resampled[label_col] = y_res
    return resampled, report
