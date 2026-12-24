"""Point d'entree de l'executable PyInstaller.

Ne pas lancer a la main : utilisez ``scripts/build_exe.py``. Ce fichier est
volontairement minimal (aucun import lourd au niveau module) pour que
l'analyse de PyInstaller ne tire que les dependances reellement necessaires.

Diagnostic
----------
``AASR-IDS.exe --selftest`` execute un test **sans interface graphique** : il
charge la configuration et le modele embarques (ce qui declenche l'unpickling
joblib du preprocesseur), score l'echantillon livre et ecrit un compte rendu
``exe_selftest.json`` a cote de l'executable. Utile pour verifier le bundle sur
une machine sans Python ni affichage.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path


def _selftest() -> int:
    """Score l'echantillon embarque et ecrit ``exe_selftest.json``."""
    from ids.data.load import read_csv_robust
    from ids.deploy.inference import FlowScorer
    from ids.gui import resources

    output = Path(resources.output_root()) / "exe_selftest.json"
    report: dict[str, object] = {
        "ok": False,
        "frozen": resources.is_frozen(),
        "resource_root": str(resources.resource_root()),
        "output_root": str(resources.output_root()),
    }

    try:
        cfg = resources.load_app_config()
        sample = resources.sample_csv()
        frame = read_csv_robust(sample).reset_index(drop=True)
        scorer = FlowScorer.from_artifacts(cfg)
        result = scorer.score_frame(frame)
        report.update(
            {
                "ok": True,
                "config": str(getattr(cfg, "source", "?")),
                "sample": str(sample) if sample is not None else None,
                "n_rows": int(result.n_rows),
                "n_alerts": int(result.n_alerts),
                "threshold": float(result.metadata.threshold),
                "n_input_features": int(result.metadata.n_input_features),
                "latency_ms_per_flow": float(result.latency_ms_per_flow),
            }
        )
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()

    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("ok") else 1


def main() -> int:
    if "--selftest" in sys.argv:
        return _selftest()

    from ids.gui import launch

    return launch()


if __name__ == "__main__":
    sys.exit(main())
