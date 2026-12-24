"""Interface graphique de test du projet AASR-IDS (Tkinter).

Usage
-----
    .venv\\Scripts\\python.exe scripts\\run_gui.py

Equivalent a ``ids-aasr gui``. Necessite un affichage graphique.
"""

from __future__ import annotations

import sys

from _bootstrap import bootstrap

bootstrap()

from ids.gui import launch  # noqa: E402

if __name__ == "__main__":
    sys.exit(launch())
