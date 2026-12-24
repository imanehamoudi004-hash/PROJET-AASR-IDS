"""Interface graphique (Tkinter) de demonstration et de test.

Import paresseux : ``ids.gui`` ne charge ``tkinter`` qu'a l'appel de ``launch``,
afin que le reste du package reste utilisable sans environnement graphique.
"""

from __future__ import annotations

from typing import Any

__all__ = ["launch"]


def launch(*args: Any, **kwargs: Any) -> int:
    """Ouvre la fenetre principale et bloque jusqu'a sa fermeture."""
    from ids.gui.app import launch as _launch

    return _launch(*args, **kwargs)
