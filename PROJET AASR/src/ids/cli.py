"""Point d'entree CLI : ``ids-aasr eda`` / ``preprocess`` / ``select`` / ``models``
/ ``explain``.

Exemples
--------
    ids-aasr eda --data auto
    ids-aasr eda --data synthetic
    ids-aasr preprocess --data real --sample-rows 400000
    ids-aasr select --data synthetic
    ids-aasr models --data synthetic
    ids-aasr explain --data synthetic
    ids-aasr score --input flux.csv --limit 500
    ids-aasr deploy
    ids-aasr gui
    ids-aasr info
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence

from ids.config import load_config
from ids.deploy.demo import run_deployment_demo
from ids.deploy.service import run_inference
from ids.logging_utils import setup_logging
from ids.pipeline import (
    run_all_pipeline,
    run_eda_pipeline,
    run_explain_pipeline,
    run_models_pipeline,
    run_preprocess_pipeline,
    run_selection_pipeline,
)

LOGGER = logging.getLogger(__name__)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, default=None, help="Chemin du YAML de configuration")
    parser.add_argument(
        "--data",
        choices=["auto", "real", "synthetic"],
        default="auto",
        help="auto = synthetique si data/raw est vide (defaut)",
    )
    parser.add_argument("--force-raw", action="store_true", help="Reconstruit le cache brut")
    parser.add_argument("--force-clean", action="store_true", help="Reconstruit le cache nettoye")
    parser.add_argument(
        "--max-rows-per-file", type=int, default=None, help="Limite de lignes par CSV"
    )
    parser.add_argument(
        "--sample-rows", type=int, default=None, help="Plafond global apres concatenation"
    )
    parser.add_argument("--verbose", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ids-aasr",
        description="AASR-IDS : EDA, pretraitement et modelisation CIC-IDS2017/2018.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    eda = sub.add_parser("eda", help="Etape 1 : audit qualite + EDA + figures")
    _add_common(eda)

    pre = sub.add_parser("preprocess", help="Etape 2 : split, pipeline, artefacts")
    _add_common(pre)

    select = sub.add_parser("select", help="Etape 3 : selection de variables")
    _add_common(select)

    models = sub.add_parser(
        "models", help="Etapes 4-5 : entrainement, comparaison et evaluation test"
    )
    _add_common(models)

    explain = sub.add_parser(
        "explain", help="Etape 6 : erreurs FP/FN, SHAP et fuite controlee"
    )
    _add_common(explain)

    score = sub.add_parser(
        "score", help="Etape 7 : inference sur un CSV de flux + alertes CEF/Syslog"
    )
    _add_common(score)
    score.add_argument("--input", required=True, help="CSV de flux CIC a scorer")
    score.add_argument("--output", default=None, help="CSV de predictions")
    score.add_argument("--cef-file", default=None, help="Fichier d'alertes CEF")
    score.add_argument("--threshold", type=float, default=None, help="Seuil (ecrase l'etape 5)")
    score.add_argument("--limit", type=int, default=None, help="Ne scorer que les N premiers flux")
    score.add_argument(
        "--alerts-only", action="store_true", help="N'ecrire que les flux alertes"
    )
    score.add_argument("--send-syslog", action="store_true", help="Envoyer les alertes en Syslog")
    score.add_argument("--syslog-host", default=None)
    score.add_argument("--syslog-port", type=int, default=None)
    score.add_argument("--syslog-protocol", choices=["udp", "tcp"], default=None)

    deploy = sub.add_parser(
        "deploy", help="Etape 7 : demonstration d'inference + figure d'architecture"
    )
    _add_common(deploy)
    deploy.add_argument("--rows", type=int, default=None, help="Taille de l'echantillon de test")

    all_cmd = sub.add_parser("all", help="Etapes 1 + 2 d'affilee")
    _add_common(all_cmd)

    gui = sub.add_parser("gui", help="Interface graphique de test (Tkinter)")
    gui.add_argument("--config", type=str, default=None, help="Chemin du YAML de configuration")

    sub.add_parser("info", help="Affiche les instructions de telechargement des donnees")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(verbose=getattr(args, "verbose", False))

    if args.command == "info":
        from ids.data.acquire import dataset_instructions

        print(dataset_instructions())
        return 0

    if args.command == "gui":
        from ids.gui import launch

        return launch(args.config)

    cfg = load_config(args.config)
    common = dict(
        mode=args.data,
        force_raw=args.force_raw,
        force_clean=args.force_clean,
        max_rows_per_file=args.max_rows_per_file,
        sample_rows=args.sample_rows,
    )

    if args.command == "eda":
        summary = run_eda_pipeline(cfg, **common)
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    elif args.command == "preprocess":
        result = run_preprocess_pipeline(cfg, **common)
        printable = {
            "dataset_origin": result["dataset_origin"],
            "features": result["features"],
            "classes": result["classes"],
            "split": result["split_result"].report,
            "imbalance": result["imbalance"],
            "paths": {k: str(v) for k, v in result["paths"].items()},
        }
        print(json.dumps(printable, indent=2, ensure_ascii=False, default=str))
    elif args.command == "select":
        result = run_selection_pipeline(cfg, **common)
        summary = result["summary"]
        print(
            json.dumps(
                {
                    "dataset_origin": result["dataset_origin"],
                    "n_input_features": summary["n_input_features"],
                    "n_selected": summary["n_selected"],
                    "selection_rule": summary["selection_rule"],
                    "selected_features": result["selected_features"],
                    "paths": {k: str(v) for k, v in result["paths"].items()},
                },
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        )
    elif args.command == "models":
        result = run_models_pipeline(cfg, **common)
        comparison = result["comparison"].copy()
        printable = {
            "dataset_origin": result["dataset_origin"],
            "n_features_selected": result["n_features_selected"],
            "n_features_available": result["n_features_available"],
            "best_model": result["best_model"],
            "operating_point": result["operating_point"],
            "comparison": json.loads(comparison.to_json(orient="records")),
            "paths": result["paths"],
        }
        print(json.dumps(printable, indent=2, ensure_ascii=False, default=str))
    elif args.command == "explain":
        result = run_explain_pipeline(cfg, **common)
        summary = result["summary"]
        print(
            json.dumps(
                {
                    "dataset_origin": summary["dataset_origin"],
                    "best_model": summary["best_model"],
                    "errors": {
                        key: value
                        for key, value in summary["errors"].items()
                        if key
                        in {
                            "n_normal",
                            "n_attack",
                            "false_positives",
                            "false_negatives",
                            "attack_misclass",
                            "fp_rate",
                            "fn_rate",
                        }
                    },
                    "shap_top_features": summary["shap"]["top_features"],
                    "leakage": summary["leakage"]["results"],
                    "paths": summary["paths"],
                },
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        )
    elif args.command == "score":
        summary = run_inference(
            cfg,
            args.input,
            output_path=args.output,
            cef_path=args.cef_file,
            threshold=args.threshold,
            limit=args.limit,
            send=args.send_syslog,
            syslog_host=args.syslog_host,
            syslog_port=args.syslog_port,
            syslog_protocol=args.syslog_protocol,
            include_normal=not args.alerts_only,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    elif args.command == "deploy":
        summary = run_deployment_demo(cfg, rows=args.rows)
        print(
            json.dumps(
                {
                    "dataset_origin": summary["dataset_origin"],
                    "n_rows": summary["n_rows"],
                    "n_alerts": summary["n_alerts"],
                    "metrics": summary["metrics"],
                    "latency_ms_per_flow": summary["latency_ms_per_flow"],
                    "paths": summary["paths"],
                },
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        )
    elif args.command == "all":
        result = run_all_pipeline(cfg, **common)
        print(
            json.dumps(
                {
                    "eda_report": result["eda"]["report_path"],
                    "features": result["preprocess"]["features"],
                    "classes": result["preprocess"]["classes"],
                },
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
