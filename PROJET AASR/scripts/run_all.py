"""Etapes 1 + 2 d'affilee."""

from __future__ import annotations

import sys

from _bootstrap import bootstrap

bootstrap()

from ids.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["all", *sys.argv[1:]]))
