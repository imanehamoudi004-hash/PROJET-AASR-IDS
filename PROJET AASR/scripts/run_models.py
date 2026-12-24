"""Etapes 4-5 : entrainement, comparaison et evaluation orientee securite."""

from __future__ import annotations

import sys

from _bootstrap import bootstrap

bootstrap()

from ids.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["models", *sys.argv[1:]]))
