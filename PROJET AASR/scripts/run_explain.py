"""Etape 6 : analyse critique du modele (FP/FN, SHAP, fuite controlee)."""

from __future__ import annotations

import sys

from _bootstrap import bootstrap

bootstrap()

from ids.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["explain", *sys.argv[1:]]))
