"""Etape 7 : inference sur un CSV de flux et emission d'alertes SIEM.

Exemple
-------
    .venv\\Scripts\\python.exe scripts\\run_inference.py --input flux.csv --limit 500

Le fichier d'entree doit contenir les variables CICFlowMeter utilisees par le
modele (voir artifacts/feature_columns.json). Les colonnes de contexte
(IP, ports, horodatage) sont recopiees dans la sortie et les alertes.
"""

from __future__ import annotations

import sys

from _bootstrap import bootstrap

bootstrap()

from ids.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["score", *sys.argv[1:]]))
