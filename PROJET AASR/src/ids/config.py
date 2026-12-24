"""Chargement et acces a la configuration du projet.

La configuration est un fichier YAML unique (configs/config.yaml). Ce module
fournit :

- ``load_config`` : lecture + resolution de la racine du projet ;
- ``Config`` : acces par attributs (``cfg.data``) ou par chemin pointe
  (``cfg.get("split.test_size")``) ;
- ``Config.path`` : resolution d'un chemin relatif depuis la racine.

Aucune variable globale mutable : le chemin du fichier est passe explicitement
(ou deduit), ce qui rend les tests et les notebooks reproductibles.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def find_project_root(start: str | Path | None = None) -> Path:
    """Remonte les parents jusqu'a trouver pyproject.toml ou configs/config.yaml."""
    here = Path(start).resolve() if start else Path(__file__).resolve()
    candidates = [here, *here.parents]
    for parent in candidates:
        if (parent / "pyproject.toml").exists() or (parent / "configs" / "config.yaml").exists():
            return parent
    return Path.cwd().resolve()


@dataclass
class Config:
    """Wrapper minimal autour du dictionnaire YAML."""

    raw: dict[str, Any]
    root: Path
    source: Path

    # ------------------------------------------------------------------ acces
    def __getattr__(self, item: str) -> Any:
        # Appele seulement si l'attribut n'existe pas normalement.
        raw = object.__getattribute__(self, "raw")
        if item in raw:
            return raw[item]
        raise AttributeError(f"Section de configuration inconnue : {item!r}")

    def get(self, dotted: str, default: Any = None) -> Any:
        """Retourne une valeur via un chemin pointe, ex. ``data.sample_rows``."""
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    # ----------------------------------------------------------------- chemins
    def path(self, dotted: str, default: str | None = None) -> Path:
        """Resout un chemin configure (relatif a la racine du projet)."""
        value = self.get(dotted, default)
        if value is None:
            raise KeyError(f"Chemin absent de la configuration : {dotted}")
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    @property
    def paths(self) -> dict[str, Path]:
        return {
            "raw": self.path("data.raw_dir"),
            "synthetic": self.path("data.synthetic_path"),
            "interim": self.path("data.interim_dir"),
            "processed": self.path("data.processed_dir"),
            "artifacts": self.path("data.artifacts_dir"),
            "reports": self.path("data.reports_dir"),
            "figures": self.path("data.reports_dir") / "figures",
            "tables": self.path("data.reports_dir") / "tables",
            "eda": self.path("data.reports_dir") / "eda",
            "models": self.path("data.reports_dir") / "models",
            "deployment": self.path("data.reports_dir") / "deployment",
        }

    def copy(self) -> Config:
        """Copie profonde : utile pour les tests et les experiences."""
        return Config(copy.deepcopy(self.raw), self.root, self.source)

    def with_overrides(self, **overrides: Any) -> Config:
        """Copie avec surcharge de valeurs pointees (ex. test_size=0.3)."""
        cfg = self.copy()
        for dotted, value in overrides.items():
            parts = dotted.split(".")
            node = cfg.raw
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = value
        return cfg


def load_config(path: str | Path | None = None) -> Config:
    """Charge la configuration YAML et deduit la racine du projet."""
    if path is None:
        root = find_project_root()
        path = root / "configs" / "config.yaml"
    path = Path(path).resolve()

    if not path.exists():
        raise FileNotFoundError(
            f"Configuration introuvable : {path}. "
            "Lancez les scripts depuis la racine du projet ou passez --config."
        )

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    root = path.parent.parent if path.parent.name == "configs" else find_project_root(path.parent)
    return Config(raw=raw, root=root.resolve(), source=path)


def ensure_directories(cfg: Config) -> None:
    """Cree les dossiers de travail s'ils n'existent pas.

    ``paths["synthetic"]`` designe un *fichier* CSV, pas un dossier : on cree
    son parent.
    """
    for key, folder in cfg.paths.items():
        target = folder.parent if key == "synthetic" else folder
        target.mkdir(parents=True, exist_ok=True)
