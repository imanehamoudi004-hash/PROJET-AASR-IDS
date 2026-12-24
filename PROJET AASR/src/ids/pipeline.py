"""Orchestration des etapes 1-6 : donnees -> nettoyage -> EDA -> pretraitement
-> selection de variables -> entrainement et evaluation -> analyse critique.

Ce module est utilise a la fois par la CLI (``ids-aasr``) et par les scripts
``scripts/run_*.py``, afin d'eviter la duplication de logique.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from typing import Any

import joblib
import pandas as pd

from ids.config import Config, ensure_directories
from ids.data.acquire import dataset_instructions, find_raw_csvs
from ids.data.clean import clean_dataframe
from ids.data.load import build_raw_dataset
from ids.eda.report import run_eda
from ids.explain.errors import run_error_analysis
from ids.explain.leakage import run_leakage_experiment
from ids.explain.shap_explain import run_shap_analysis
from ids.features.preprocess import load_prepared, prepare_datasets
from ids.features.selection import run_feature_selection, save_selection_outputs
from ids.models.train import evaluate_test_models, run_model_comparison
from ids.utils import load_json, save_json, to_jsonable

LOGGER = logging.getLogger(__name__)


def resolve_data_mode(cfg: Config, mode: str = "auto") -> bool:
    """Retourne True si l'on doit utiliser le jeu synthetique.

    ``auto`` : synthetique uniquement si aucun CSV reel n'est present.
    """
    mode = mode.lower()
    if mode == "synthetic":
        LOGGER.warning("Mode SYNTHETIQUE force : resultats non scientifiques.")
        return True
    if mode == "real":
        if not find_raw_csvs(cfg):
            raise FileNotFoundError(
                "Aucun CSV dans data/raw/ (mode --data real).\n" + dataset_instructions()
            )
        return False
    if mode != "auto":
        raise ValueError(f"Mode de donnees inconnu : {mode!r}")
    return len(find_raw_csvs(cfg)) == 0


def _clean_cache_signature(cfg: Config) -> str:
    relevant = {
        "data": cfg.raw.get("data", {}),
        "labels": cfg.raw.get("labels", {}),
    }
    payload = json.dumps(relevant, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def get_clean_dataset(
    cfg: Config,
    *,
    synthetic: bool,
    force_raw: bool = False,
    force_clean: bool = False,
    max_rows_per_file: int | None = None,
    sample_rows: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Construit le dataset brut puis le nettoie, avec cache Parquet.

    Returns
    -------
    (df_clean, cleaning_report, raw_metadata)
    """
    ensure_directories(cfg)
    raw, raw_metadata = build_raw_dataset(
        cfg,
        synthetic=synthetic,
        force=force_raw,
        max_rows_per_file=max_rows_per_file,
        sample_rows=sample_rows,
    )

    interim = cfg.paths["interim"]
    clean_path = interim / "cleaned.parquet"
    clean_meta_path = interim / "cleaned.meta.json"
    signature = _clean_cache_signature(cfg)
    raw_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "source_stats": raw_metadata.get("source_stats"),
                "params": raw_metadata.get("params"),
            },
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()[:16]

    if clean_path.exists() and clean_meta_path.exists() and not force_clean:
        with clean_meta_path.open("r", encoding="utf-8") as fh:
            cached = json.load(fh)
        if (
            cached.get("signature") == signature
            and cached.get("raw_fingerprint") == raw_fingerprint
            and cached.get("origin") == raw_metadata.get("origin")
            and cached.get("raw_rows") == int(len(raw))
        ):
            LOGGER.info("Cache nettoye valide : %s", clean_path.name)
            cleaned = pd.read_parquet(clean_path)
            report = cached.get("cleaning_report", {})
            return cleaned, report, raw_metadata

    LOGGER.info("Nettoyage des donnees")
    cleaned, report = clean_dataframe(raw, cfg)
    cleaned.to_parquet(clean_path, index=False, compression="zstd")

    save_json(report, cfg.paths["tables"] / "cleaning_report.json")
    save_json(
        {
            "signature": signature,
            "raw_fingerprint": raw_fingerprint,
            "origin": raw_metadata.get("origin"),
            "raw_rows": int(len(raw)),
            "clean_rows": int(len(cleaned)),
            "dataset_warning": raw_metadata.get("warning", ""),
            "cleaning_report": report,
        },
        clean_meta_path,
    )
    return cleaned, report, raw_metadata


def run_eda_pipeline(
    cfg: Config,
    *,
    mode: str = "auto",
    force_raw: bool = False,
    force_clean: bool = False,
    max_rows_per_file: int | None = None,
    sample_rows: int | None = None,
) -> dict[str, Any]:
    """Execute l'etape 1 complete (acquisition, nettoyage, EDA)."""
    ensure_directories(cfg)
    synthetic = resolve_data_mode(cfg, mode)
    cleaned, report, raw_metadata = get_clean_dataset(
        cfg,
        synthetic=synthetic,
        force_raw=force_raw,
        force_clean=force_clean,
        max_rows_per_file=max_rows_per_file,
        sample_rows=sample_rows,
    )
    summary = run_eda(cleaned, cfg, raw_metadata, report)
    summary["cleaning_report_path"] = str(cfg.paths["tables"] / "cleaning_report.json")
    summary["report_path"] = str(cfg.paths["eda"] / "eda_report.md")
    summary["processed_cleaned"] = str(cfg.paths["interim"] / "cleaned.parquet")
    return summary


def run_preprocess_pipeline(
    cfg: Config,
    *,
    mode: str = "auto",
    force_raw: bool = False,
    force_clean: bool = False,
    max_rows_per_file: int | None = None,
    sample_rows: int | None = None,
) -> dict[str, Any]:
    """Execute l'etape 2 complete (split, pipeline, artefacts)."""
    ensure_directories(cfg)
    synthetic = resolve_data_mode(cfg, mode)
    cleaned, report, raw_metadata = get_clean_dataset(
        cfg,
        synthetic=synthetic,
        force_raw=force_raw,
        force_clean=force_clean,
        max_rows_per_file=max_rows_per_file,
        sample_rows=sample_rows,
    )
    result = prepare_datasets(cfg, cleaned, report, raw_metadata)
    result["dataset_origin"] = raw_metadata.get("origin")
    result["dataset_warning"] = raw_metadata.get("warning", "")
    return result


def run_selection_pipeline(
    cfg: Config,
    *,
    mode: str = "auto",
    force_raw: bool = False,
    force_clean: bool = False,
    max_rows_per_file: int | None = None,
    sample_rows: int | None = None,
) -> dict[str, Any]:
    """Execute l'etape 3 : selection de variables sur les splits prepares.

    Si les splits sont absents ou ne correspondent pas au mode de donnees
    demande, l'etape 2 est rejouee avant la selection. Le test n'est jamais lu.
    """
    ensure_directories(cfg)
    synthetic = resolve_data_mode(cfg, mode)
    expected_origin = "SYNTHETIC_DEMO" if synthetic else "CIC_IDS"
    train_path = cfg.paths["processed"] / "train.parquet"

    need_preprocess = force_raw or force_clean or not train_path.exists()
    metadata: dict[str, Any] = {}
    if not need_preprocess:
        _, _, _, metadata = load_prepared(cfg)
        origin = metadata.get("dataset", {}).get("origin")
        if origin != expected_origin:
            LOGGER.warning(
                "Splits prepares pour %s, mode demande %s : re-execution de l'etape 2.",
                origin,
                expected_origin,
            )
            need_preprocess = True

    if need_preprocess:
        prepared = run_preprocess_pipeline(
            cfg,
            mode=mode,
            force_raw=force_raw,
            force_clean=force_clean,
            max_rows_per_file=max_rows_per_file,
            sample_rows=sample_rows,
        )
        metadata = {
            "features": prepared["features"],
            "dataset": {
                "origin": prepared.get("dataset_origin", expected_origin),
            },
        }

    train, _, _, metadata = load_prepared(cfg)
    if train is None:
        raise FileNotFoundError(
            f"Split d'entrainement introuvable dans {cfg.paths['processed']}."
        )
    features = metadata.get("features")
    if isinstance(features, int):
        features = None
    result = run_feature_selection(cfg, train, features=features)
    paths = save_selection_outputs(
        cfg,
        result,
        dataset_origin=metadata.get("dataset", {}).get("origin", expected_origin),
    )
    result["paths"] = paths
    result["dataset_origin"] = metadata.get("dataset", {}).get("origin", expected_origin)
    return result


def _resolve_model_features(
    cfg: Config,
    train: pd.DataFrame,
    metadata: dict[str, Any],
    selection: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Determine les variables d'entree du modele.

    Returns
    -------
    (selected_features, all_preprocessed_features)
    """
    feature_path = cfg.paths["artifacts"] / "feature_columns.json"
    all_features: list[str] = []
    if feature_path.exists():
        all_features = list(load_json(feature_path).get("features", []))
    if not all_features:
        excluded = {
            "label_id",
            "label_family",
            "Label",
            "_row_id",
            "source_file",
            "capture_day",
        }
        all_features = [column for column in train.columns if column not in excluded]

    available = [feature for feature in all_features if feature in train.columns]
    missing = [feature for feature in all_features if feature not in train.columns]
    if missing:
        LOGGER.warning(
            "%d variables configurees absentes du train : %s",
            len(missing),
            ", ".join(missing[:5]),
        )

    if cfg.get("models.use_selected_features", True):
        chosen = [
            feature
            for feature in selection.get("selected_features", [])
            if feature in available
        ]
        if not chosen:
            LOGGER.warning(
                "Aucune variable selectionnee disponible : repli sur les %d variables pretraitees.",
                len(available),
            )
            chosen = available
    else:
        chosen = available

    if not chosen:
        raise ValueError("Aucune variable exploitable pour entrainer les modeles.")
    return chosen, all_features


def run_models_pipeline(
    cfg: Config,
    *,
    mode: str = "auto",
    force_raw: bool = False,
    force_clean: bool = False,
    max_rows_per_file: int | None = None,
    sample_rows: int | None = None,
) -> dict[str, Any]:
    """Execute les etapes 4-5 : entrainement, comparaison, evaluation test.

    Pre-requis : splits pretraites (etape 2) et selection de variables (etape 3).
    Si l'un des deux manque ou ne correspond pas au mode de donnees demande, il
    est rejoue automatiquement. Le test n'est lu qu'une seule fois, apres le
    choix des hyperparametres sur le train (validation croisee) et la
    comparaison sur la validation.
    """
    ensure_directories(cfg)
    synthetic = resolve_data_mode(cfg, mode)
    expected_origin = "SYNTHETIC_DEMO" if synthetic else "CIC_IDS"
    processed = cfg.paths["processed"]
    artifacts = cfg.paths["artifacts"]
    selection_path = artifacts / "selected_features.json"

    try:
        train, val, test, metadata = load_prepared(cfg)
        origin = metadata.get("dataset", {}).get("origin")
    except FileNotFoundError:
        train = val = test = None
        metadata = {}
        origin = None

    selection: dict[str, Any] = {}
    if selection_path.exists():
        selection = load_json(selection_path)

    needs_step3 = (
        force_raw
        or force_clean
        or train is None
        or not selection
        or selection.get("dataset_origin") != origin
        or origin != expected_origin
    )
    if needs_step3:
        LOGGER.info("Splits ou selection absents/obsoletes : execution des etapes 2-3.")
        run_selection_pipeline(
            cfg,
            mode=mode,
            force_raw=force_raw,
            force_clean=force_clean,
            max_rows_per_file=max_rows_per_file,
            sample_rows=sample_rows,
        )
        train, val, test, metadata = load_prepared(cfg)
        origin = metadata.get("dataset", {}).get("origin")
        selection = load_json(selection_path)

    if train is None or len(train) == 0:
        raise ValueError("Split d'entrainement vide : impossible d'entrainer les modeles.")
    if test is None or len(test) == 0:
        raise ValueError("Split de test vide : impossible d'evaluer les modeles.")

    class_names = list(metadata.get("classes", []))
    if not class_names:
        raise ValueError("Liste des classes absente de prepare_metadata.json.")

    selected_features, all_features = _resolve_model_features(cfg, train, metadata, selection)
    LOGGER.info(
        "Modelisation sur %d variables (%d disponibles apres pretraitement)",
        len(selected_features),
        len(all_features),
    )

    normal_id = 0
    mapping_path = artifacts / "label_mapping.json"
    if mapping_path.exists():
        normal_id = int(load_json(mapping_path).get("normal_class_id", 0))

    preprocessor = None
    preprocessor_path = artifacts / "preprocessor.joblib"
    if preprocessor_path.exists():
        preprocessor = joblib.load(preprocessor_path)

    raw_test = None
    raw_test_path = processed / "test_raw.parquet"
    if raw_test_path.exists():
        raw_test = pd.read_parquet(raw_test_path)
        if len(raw_test) != len(test):
            LOGGER.warning(
                "test_raw.parquet (%d lignes) et test.parquet (%d lignes) ne sont pas alignes : "
                "mesure end-to-end desactivee.",
                len(raw_test),
                len(test),
            )
            raw_test = None

    training = run_model_comparison(
        cfg,
        train,
        features=selected_features,
        class_names=class_names,
        val=val,
        dataset_origin=origin or expected_origin,
    )

    evaluation = evaluate_test_models(
        cfg,
        models=training["models"],
        test=test,
        features=selected_features,
        all_features=all_features,
        class_names=class_names,
        comparison=training["comparison"],
        best_name=training["best_name"],
        normal_id=normal_id,
        preprocessor=preprocessor,
        raw_test=raw_test,
        dataset_origin=origin or expected_origin,
    )

    summary = {
        "dataset_origin": origin or expected_origin,
        "n_features_selected": len(selected_features),
        "n_features_available": len(all_features),
        "classes": class_names,
        "models": list(training["models"]),
        "best_model": training["best_name"],
        "comparison": evaluation["comparison"],
        "cv_results": training["cv_results"],
        "operating_point": evaluation["operating_point"],
        "evaluation": evaluation["summary"],
        "paths": {
            **{key: str(value) for key, value in evaluation["paths"].items()},
            "best_params": str(artifacts / "best_params.json"),
            "model": str(artifacts / "model.joblib"),
            "comparison": str(cfg.paths["tables"] / "model_comparison.csv"),
        },
    }
    save_json(
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_origin": summary["dataset_origin"],
            "best_model": summary["best_model"],
            "n_features_selected": summary["n_features_selected"],
            "operating_point": summary["operating_point"],
            "paths": summary["paths"],
        },
        cfg.paths["models"] / "run_summary.json",
    )
    return summary


def run_explain_pipeline(
    cfg: Config,
    *,
    mode: str = "auto",
    force_raw: bool = False,
    force_clean: bool = False,
    max_rows_per_file: int | None = None,
    sample_rows: int | None = None,
) -> dict[str, Any]:
    """Execute l'etape 6 : erreurs FP/FN, SHAP et fuite controlee.

    Pre-requis : modeles entrainees et evaluations de l'etape 5. Si les
    artefacts manquent ou correspondent a un autre mode de donnees, les etapes
    2-5 sont rejouees. Cette etape ne modifie ni le modele ni le split : elle
    explique le comportement deja mesure sur le test.
    """
    ensure_directories(cfg)
    synthetic = resolve_data_mode(cfg, mode)
    expected_origin = "SYNTHETIC_DEMO" if synthetic else "CIC_IDS"
    processed = cfg.paths["processed"]
    artifacts = cfg.paths["artifacts"]
    params_path = artifacts / "best_params.json"

    required = [
        params_path,
        artifacts / "model.joblib",
        artifacts / "selected_features.json",
        artifacts / "label_mapping.json",
        processed / "test.parquet",
        processed / "test_raw.parquet",
        processed / "test_predictions.parquet",
    ]
    missing = [path for path in required if not path.exists()]
    origin: str | None = None
    if params_path.exists():
        origin = load_json(params_path).get("dataset_origin")

    if missing or origin != expected_origin:
        LOGGER.info(
            "Artefacts de l'etape 5 absents ou obsoletes (%s) : execution des etapes 2-5.",
            ", ".join(path.name for path in missing) or f"origine={origin}",
        )
        run_models_pipeline(
            cfg,
            mode=mode,
            force_raw=force_raw,
            force_clean=force_clean,
            max_rows_per_file=max_rows_per_file,
            sample_rows=sample_rows,
        )
        origin = load_json(params_path).get("dataset_origin")

    origin = origin or expected_origin
    LOGGER.info("Analyse critique du modele sur l'origine %s", origin)

    errors = run_error_analysis(cfg, dataset_origin=origin)
    shap_result = run_shap_analysis(cfg)
    try:
        leakage = run_leakage_experiment(cfg, dataset_origin=origin)
        leakage_payload: dict[str, Any] = {
            "status": "ok",
            "results": to_jsonable(leakage["results"].to_dict(orient="records")),
            "split_report": to_jsonable(leakage["split_report"]),
        }
        leakage_paths = {key: str(value) for key, value in leakage["paths"].items()}
    except (ValueError, FileNotFoundError) as exc:
        # Sur un cache brut nettoye, les colonnes d'identifiants (IP, ports,
        # Timestamp) sont exclues par conception anti-fuite : l'experience de
        # fuite controlee ne peut pas etre rejouee sans recharger les CSV bruts.
        reason = str(exc)
        LOGGER.warning("Experience de fuite controlee non executee : %s", reason)
        leakage = None
        leakage_payload = {
            "status": "blocked",
            "reason": reason,
            "explanation": (
                "Le cache brut nettoye ne conserve pas les colonnes d'identifiants "
                "(Source IP, Destination IP, Source Port, Timestamp), exclues par "
                "conception anti-fuite. L'experience de fuite controlee requiert un "
                "cache brut conservant ces colonnes hors matrice X ; elle n'est donc "
                "pas rejouee sur ce run. Aucun resultat de fuite synthetique n'est "
                "reporte ici."
            ),
            "results": [],
            "split_report": None,
        }
        leakage_paths = {}

    error_payload = {
        key: value
        for key, value in errors["summary"].items()
        if not isinstance(value, pd.DataFrame)
    }
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_origin": origin,
        "best_model": load_json(params_path).get("best_model"),
        "errors": to_jsonable(error_payload),
        "shap": to_jsonable(shap_result["summary"]),
        "leakage": leakage_payload,
        "paths": {
            **{key: str(value) for key, value in errors["paths"].items()},
            **{key: str(value) for key, value in shap_result["paths"].items()},
            **leakage_paths,
        },
    }
    save_json(summary, cfg.paths["models"] / "explain_summary.json")
    if leakage is not None:
        leakage_desc = ", ".join(
            f"{row['configuration']}={row['f1_macro']:.3f}"
            for row in leakage_payload["results"]
        )
    else:
        leakage_desc = "blocked (identifiants absents du cache brut)"
    LOGGER.info(
        "Etape 6 terminee : %d FP, %d FN, fuite=%s",
        error_payload["false_positives"],
        error_payload["false_negatives"],
        leakage_desc,
    )
    return {
        "dataset_origin": origin,
        "best_model": summary["best_model"],
        "errors": errors,
        "shap": shap_result,
        "leakage": leakage,
        "summary": summary,
        "paths": summary["paths"],
    }


def run_all_pipeline(
    cfg: Config,
    *,
    mode: str = "auto",
    force_raw: bool = False,
    force_clean: bool = False,
    max_rows_per_file: int | None = None,
    sample_rows: int | None = None,
) -> dict[str, Any]:
    summary = run_eda_pipeline(
        cfg,
        mode=mode,
        force_raw=force_raw,
        force_clean=force_clean,
        max_rows_per_file=max_rows_per_file,
        sample_rows=sample_rows,
    )
    prepared = run_preprocess_pipeline(
        cfg,
        mode=mode,
        force_raw=False,
        force_clean=False,
        max_rows_per_file=max_rows_per_file,
        sample_rows=sample_rows,
    )
    return {"eda": summary, "preprocess": prepared}
