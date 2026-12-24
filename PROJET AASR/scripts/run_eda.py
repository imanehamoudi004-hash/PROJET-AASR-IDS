"""Etape 1 : acquisition + nettoyage + EDA.

Usage :
    python scripts/run_eda.py                     # auto (reel si data/raw non vide)
    python scripts/run_eda.py --data synthetic    # demonstration immediate
    python scripts/run_eda.py --data real --sample-rows 400000
"""

from __future__ import annotations

import sys

from _bootstrap import bootstrap

bootstrap()

from ids.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["eda", *sys.argv[1:]]))
