"""Resolution des ressources et de la configuration pour l'interface.

Deux racines coexistent :

- ``resource_root`` : ressources en **lecture** (``configs/``, ``artifacts/``,
  ``reports/``, echantillons). Dans un executable PyInstaller, il pointe vers le
  dossier temporaire d'extraction (``sys._MEIPASS``).
- ``output_root`` : dossier **inscriptible** ou l'interface depose ses exports.
  Dans un executable, c'est le dossier qui contient le ``.exe`` ; sinon la racine
  du projet.

Cette separation permet a l'executable de lire des artefacts embarques tout en
ecrivant a cote de lui, sans jamais modifier son propre bundle.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from ids.config import Config, load_config
from ids.utils import load_json

APP_NAME = "AASR-IDS"
APP_VERSION = "0.1.0"
APP_SUBTITLE = "Detection d'intrusions multi-classes - interface de test"

# Artefacts lus par l'interface (nom affiche -> chemin relatif a la racine).
ARTIFACT_FILES: tuple[tuple[str, str], ...] = (
    ("Modele", "artifacts/model.joblib"),
    ("Preprocesseur", "artifacts/preprocessor.joblib"),
    ("Mapping des classes", "artifacts/label_mapping.json"),
    ("Variables d'entree", "artifacts/feature_columns.json"),
    ("Hyperparametres", "artifacts/best_params.json"),
    ("Variables selectionnees", "artifacts/selected_features.json"),
    ("Evaluation (test)", "reports/models/evaluation_summary.json"),
    ("Figure d'architecture", "reports/figures/17_deployment_architecture.png"),
)


def is_frozen() -> bool:
    """Vrai lorsque le code tourne dans un executable PyInstaller."""
    return bool(getattr(sys, "frozen", False))


def resource_root() -> Path:
    """Racine des ressources en lecture."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    from ids.config import find_project_root

    return find_project_root()


def output_root() -> Path:
    """Dossier inscriptible pour les exports."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return resource_root()


def load_app_config(path: str | Path | None = None) -> Config:
    """Charge la configuration, en pointant vers les ressources embarquees."""
    if path is not None:
        return load_config(path)
    return load_config(resource_root() / "configs" / "config.yaml")


def sample_csv() -> Path | None:
    """Echantillon de flux livre avec le projet (demo d'inference)."""
    candidate = resource_root() / "data" / "samples" / "cicids_sample.csv"
    return candidate if candidate.exists() else None


def evaluation_summary() -> dict[str, Any]:
    path = resource_root() / "reports" / "models" / "evaluation_summary.json"
    return load_json(path) if path.exists() else {}


def best_params() -> dict[str, Any]:
    path = resource_root() / "artifacts" / "best_params.json"
    return load_json(path) if path.exists() else {}


def architecture_figure() -> Path | None:
    path = resource_root() / "reports" / "figures" / "17_deployment_architecture.png"
    return path if path.exists() else None


def deployment_output_dir() -> Path:
    folder = output_root() / "reports" / "deployment"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def artifact_rows() -> list[dict[str, Any]]:
    """Etat de presence et taille des artefacts attendus."""
    root = resource_root()
    rows: list[dict[str, Any]] = []
    for label, relative in ARTIFACT_FILES:
        path = root / relative
        rows.append(
            {
                "label": label,
                "path": str(path),
                "relative": relative,
                "exists": path.exists(),
                "size_kb": round(path.stat().st_size / 1024, 1) if path.exists() else 0.0,
            }
        )
    return rows


def project_scripts_dir() -> Path | None:
    """Dossier des scripts (uniquement en execution depuis les sources)."""
    candidate = resource_root() / "scripts"
    if candidate.is_dir() and (candidate / "run_models.py").exists():
        return candidate
    return None
