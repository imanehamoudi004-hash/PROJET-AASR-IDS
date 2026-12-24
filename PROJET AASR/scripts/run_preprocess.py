"""Etape 2 : nettoyage, split train/val/test, pretraitement, artefacts.

Usage :
    python scripts/run_preprocess.py
    python scripts/run_preprocess.py --data synthetic
    python scripts/run_preprocess.py --data real --force-clean
"""

from __future__ import annotations

import sys

from _bootstrap import bootstrap

bootstrap()

from ids.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["preprocess", *sys.argv[1:]]))
