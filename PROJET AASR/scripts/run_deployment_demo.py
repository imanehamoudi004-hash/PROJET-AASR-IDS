"""Etape 7 : demonstration du deploiement (echantillon de test + figure F17)."""

from __future__ import annotations

import sys

from _bootstrap import bootstrap

bootstrap()

from ids.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["deploy", *sys.argv[1:]]))
