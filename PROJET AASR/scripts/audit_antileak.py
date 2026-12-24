"""Audit anti-fuite et controle des scores anormalement parfaits (Sujet 1).

Lit uniquement les artefacts et splits produits par le pipeline, calcule les
chevauchements exacts de flux entre train/val/test, verifie l'absence de
colonies identifiantes dans le modele, resume les variables les plus discriminantes
et la matrice de confusion, puis ecrit ``reports/models/anti_leakage_audit.json``
et ``reports/models/anti_leakage_audit.md``. Aucune metrique n'est inventee :
les champs absents sont marques ``null`` / ``[A COMPLÉTER]``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from ids.config import load_config
from ids.utils import load_json

FORBIDDEN = {
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Source Port",
    "Timestamp",
    "SimillarHTTP",
    "Unnamed: 0",
    "Label",
    "label",
    "label_id",
    "label_family",
    "source_file",
    "capture_day",
    "_row_id",
    "oracle_fuite",
}


def _row_hashes(frame: pd.DataFrame, columns: list[str]) -> set[int]:
    """Hash exact des lignes sur les colonnes features (même logique que le pipeline)."""
    if not columns:
        return set()
    from ids.utils import hash_rows

    return set(hash_rows(frame, columns).astype("int64").tolist())


def _top_features(cfg: Any, limit: int = 10) -> list[str]:
    path = cfg.paths["tables"] / "feature_selection_scores.csv"
    if not path.exists():
        return []
    scores = pd.read_csv(path)
    feature_col = next((c for c in scores.columns if c.lower() == "feature"), scores.columns[0])
    score_col = next(
        (c for c in scores.columns if c.lower() in {"score", "importance", "combined_score", "rf_importance"}),
        None,
    )
    if score_col:
        scores = scores.sort_values(score_col, ascending=False)
    return [str(v) for v in scores[feature_col].head(limit).tolist()]


def main() -> int:
    cfg = load_config()
    artifacts = cfg.paths["artifacts"]
    tables = cfg.paths["tables"]
    models = cfg.paths["models"]

    feature_columns = list(load_json(artifacts / "feature_columns.json")["features"])
    selected = list(load_json(artifacts / "selected_features.json").get("selected_features", []))
    cleaning = load_json(tables / "cleaning_report.json")
    eval_summary = load_json(models / "evaluation_summary.json") if (models / "evaluation_summary.json").exists() else {}
    explain_summary = (
        load_json(models / "explain_summary.json") if (models / "explain_summary.json").exists() else {}
    )
    leakage_summary = (
        load_json(tables / "leakage_experiment_summary.json")
        if (tables / "leakage_experiment_summary.json").exists()
        else {}
    )

    splits = {}
    for name in ("train", "val", "test"):
        path = cfg.paths["processed"] / f"{name}.parquet"
        splits[name] = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)

    overlap: dict[str, Any] = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        cols = [c for c in feature_columns if c in splits[a].columns and c in splits[b].columns]
        ha, hb = _row_hashes(splits[a], cols), _row_hashes(splits[b], cols)
        overlap[f"{a}_inter_{b}"] = {
            "n_features_hashed": len(cols),
            "n_rows_a": len(splits[a]),
            "n_rows_b": len(splits[b]),
            "common_feature_rows": len(ha & hb),
        }

    forbidden_in_model = sorted(FORBIDDEN & set(feature_columns))
    forbidden_in_selected = sorted(FORBIDDEN & set(selected))
    top = _top_features(cfg)

    metrics = eval_summary.get("best_metrics") or {}
    perfect_flags = []
    if metrics:
        accuracy = metrics.get("accuracy")
        if accuracy is not None and float(accuracy) >= 0.9995:
            perfect_flags.append(f"accuracy={accuracy:.6f} >= 0.9995")
        f1 = metrics.get("f1_macro")
        if f1 is not None and float(f1) >= 0.9995:
            perfect_flags.append(f"f1_macro={f1:.6f} >= 0.9995")
        fpr = metrics.get("binary_fpr")
        recall = metrics.get("binary_recall")
        if fpr is not None and recall is not None and float(fpr) == 0.0 and float(recall) == 1.0:
            perfect_flags.append("binary_fpr=0 et binary_recall=1")

    origins = {
        "best_params": load_json(artifacts / "best_params.json").get("dataset_origin"),
        "selected_features": load_json(artifacts / "selected_features.json").get("dataset_origin"),
        "evaluation_summary": eval_summary.get("dataset_origin"),
        "explain_summary": explain_summary.get("dataset_origin"),
    }
    expected = "CIC_IDS"
    origin_consistent = all(v == expected for v in origins.values() if v is not None) and all(
        v is not None for v in origins.values()
    )

    op = eval_summary.get("operating_point") or {}
    confusion = None
    if all(op.get(k) is not None for k in ("tp", "fp", "fn", "tn")):
        confusion = {
            "scope": "binaire (Normal vs Attaque) au point de fonctionnement",
            "threshold": op.get("threshold"),
            "reel_normal": {"pred_normal": int(op["tn"]), "pred_attaque": int(op["fp"])},
            "reel_attaque": {"pred_normal": int(op["fn"]), "pred_attaque": int(op["tp"])},
        }
    leakage_info = leakage_summary.get("results") or explain_summary.get("leakage") or None
    shap_top = [row["feature"] for row in (explain_summary.get("shap", {}).get("top_features") or [])[:10]]

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "expected_origin": expected,
        "origins": origins,
        "origin_consistent": origin_consistent,
        "split_feature_overlap": overlap,
        "forbidden_columns_in_feature_columns": forbidden_in_model,
        "forbidden_columns_in_selected_features": forbidden_in_selected,
        "n_input_features": len(feature_columns),
        "n_selected_features": len(selected),
        "top_features": top,
        "perfect_score_alerts": perfect_flags,
        "cleaning": {
            "initial_rows": cleaning.get("initial", {}).get("rows"),
            "final_rows": cleaning.get("final", {}).get("rows"),
            "final_n_features": cleaning.get("final", {}).get("n_features"),
            "inf_cells": cleaning.get("inf", {}).get("cells"),
            "nan_cells_before": cleaning.get("nan", {}).get("cells_before"),
            "conflicting_dup_rows_dropped": cleaning.get("duplicates", {}).get("conflicting", {}).get("rows_dropped"),
            "exact_dup_rows_dropped": cleaning.get("duplicates", {}).get("exact", {}).get("rows_dropped"),
            "rare_classes": cleaning.get("rare_classes", {}).get("classes"),
            "constant_columns": cleaning.get("constant_columns"),
            "duplicate_columns_dropped": len(cleaning.get("duplicate_columns", [])),
            "dropped_columns": cleaning.get("dropped_columns"),
            "class_counts": cleaning.get("final", {}).get("class_counts"),
            "imbalance_ratio": cleaning.get("final", {}).get("imbalance_ratio"),
        },
        "confusion_matrix": confusion,
        "top_shap_features": shap_top,
        "leakage_experiment": leakage_info,
        "checks": {
            "no_inter_split_feature_overlap": all(
                v["common_feature_rows"] == 0 for v in overlap.values()
            ),
            "no_forbidden_columns": not forbidden_in_model and not forbidden_in_selected,
            "no_perfect_score_alert": not perfect_flags,
        },
    }

    out_json = models / "anti_leakage_audit.json"
    out_json.write_text(json.dumps(audit, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    lines = [
        "# Audit anti-fuite (Sujet 1)",
        "",
        f"- Origine attendue : `{expected}` ; origines observees : `{origins}`",
        f"- Chevauchement de flux (features identiques) train/val/test : "
        + ", ".join(f"{k}={v['common_feature_rows']}" for k, v in overlap.items()),
        f"- Colonnes identifiantes / de fuite dans `feature_columns.json` : "
        + (", ".join(forbidden_in_model) if forbidden_in_model else "aucune"),
        f"- Variables retenues : {len(selected)} / {len(feature_columns)}",
        f"- Alertes de score anormalement parfait : "
        + (" ; ".join(perfect_flags) if perfect_flags else "aucune"),
        f"- Doublons supprimes avant split : {audit['cleaning']['conflicting_dup_rows_dropped']} contradictoires, "
        f"{audit['cleaning']['exact_dup_rows_dropped']} exacts",
        f"- `inf` -> `NaN` : {audit['cleaning']['inf_cells']} cellules ; "
        f"NaN avant imputation : {audit['cleaning']['nan_cells_before']}",
        f"- Classes rares exclues (< {cleaning.get('rare_classes', {}).get('threshold', '?')}) : "
        + str(audit["cleaning"]["rare_classes"]),
        "",
        "## Variables les plus discriminantes (selection)",
        "",
        *(f"- {name}" for name in top),
        "",
        "## Variables les plus discriminantes (SHAP, test)",
        "",
        *([f"- {name}" for name in shap_top] if shap_top else ["- [À COMPLÉTER]"]),
        "",
        "## Matrice de confusion (test, point de fonctionnement)",
        "",
        "```json",
        json.dumps(audit["confusion_matrix"], ensure_ascii=False, indent=2, default=str)
        if audit["confusion_matrix"] is not None
        else "[À COMPLÉTER]",
        "```",
        "",
        "## Experience de fuite controlee",
        "",
        "```json",
        json.dumps(leakage_info, ensure_ascii=False, indent=2, default=str)
        if leakage_info is not None
        else "[À COMPLÉTER]",
        "```",
    ]
    (models / "anti_leakage_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Audit ecrit : {out_json}")
    print(json.dumps(audit["checks"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
