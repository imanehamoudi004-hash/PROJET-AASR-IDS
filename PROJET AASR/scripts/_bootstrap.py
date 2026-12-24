"""Bootstrap des scripts : ajoute src/ au PYTHONPATH et force l'UTF-8.

Permet de lancer ``python scripts/run_eda.py`` sans installation editable.
"""

from __future__ import annotations

import sys
from pathlib import Path


def bootstrap() -> Path:
    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    # Console Windows : evite les erreurs d'encodage sur les accents.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):  # pragma: no cover
        pass
    return root
