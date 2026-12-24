"""Construit l'executable autonome de l'interface (PyInstaller, mode onefile).

Usage
-----
    .venv\\Scripts\\python.exe scripts\\build_exe.py

Sortie : ``dist/AASR-IDS.exe`` (un seul fichier). L'executable embarque la
configuration, les artefacts du modele et l'echantillon de demonstration ; il
ecrit ses exports dans un dossier ``reports/`` cree a cote de lui.

Prerequis : avoir lance les etapes 2 a 5 (artefacts presents) et avoir installe
PyInstaller (``pip install ".[packaging]"`` ou l'installation automatique).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Ressources embarquees dans l'executable (chemin source relatif au projet).
DATA_FILES: tuple[str, ...] = (
    "configs/config.yaml",
    "artifacts",
    "data/samples/cicids_sample.csv",
    "reports/models/evaluation_summary.json",
    "reports/figures/17_deployment_architecture.png",
)

# Sans ces artefacts, l'executable ne peut pas scorer.
REQUIRED: tuple[str, ...] = (
    "artifacts/model.joblib",
    "artifacts/preprocessor.joblib",
    "artifacts/label_mapping.json",
    "artifacts/feature_columns.json",
)

# Imports non detectables statiquement (unpickling joblib, hooks scikit-learn).
HIDDEN_IMPORTS: tuple[str, ...] = (
    "ids.gui.app",
    "ids.features.preprocess",  # SignedLog1pTransformer depickle par joblib
    "lightgbm",
    "sklearn",
    "sklearn.base",
    "sklearn.impute",
    "sklearn.pipeline",
    "sklearn.preprocessing",
    "sklearn.utils",
    "sklearn.utils._bunch",
    "scipy",
    "scipy.sparse",
    "scipy.sparse.csgraph",
)

# Runtime hooks executes avant le script principal du bundle.
# ``pyi_rth_preload_runtimes`` charge scikit-learn (donc sklearn/.libs/
# vcomp140.dll) avant LightGBM : sans cela, lib_lightgbm.dll lie son OpenMP a
# _MEIPASS/VCOMP140.DLL, puis scikit-learn charge sa propre copie par chemin
# absolu -> deux runtimes OpenMP -> violation d'acces dans la prediction.
RUNTIME_HOOKS: tuple[str, ...] = (
    "scripts/pyi_rth_preload_runtimes.py",
)

# Bibliotheques lourdes inutiles a l'interface : exclues pour reduire la taille.
EXCLUDES: tuple[str, ...] = (
    "matplotlib",
    "seaborn",
    "shap",
    "xgboost",
    "imblearn",
    "PyQt5",
    "PySide6",
    "IPython",
    "jupyter",
    "notebook",
    "nbconvert",
)


def _ensure_pyinstaller() -> bool:
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("PyInstaller absent : installation en cours...")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "pyinstaller>=6.0"],
            cwd=str(ROOT),
        )
        return result.returncode == 0
    return True


def _missing_required() -> list[str]:
    return [rel for rel in REQUIRED if not (ROOT / rel).exists()]


def _add_data_args() -> list[str]:
    separator = os.pathsep  # ';' sous Windows, ':' ailleurs
    args: list[str] = []
    for relative in DATA_FILES:
        source = ROOT / relative
        if not source.exists():
            print(f"[avertissement] ressource absente, ignoree : {relative}")
            continue
        destination = relative if source.is_dir() else str(Path(relative).parent)
        args += ["--add-data", f"{source}{separator}{destination}"]
    return args


def build(*, clean: bool = True) -> Path:
    missing = _missing_required()
    if missing:
        raise SystemExit(
            "Artefacts manquants : "
            + ", ".join(missing)
            + "\nLancez d'abord les etapes 2 a 5 (ids-aasr preprocess, select, models)."
        )
    if not _ensure_pyinstaller():
        raise SystemExit("Installation de PyInstaller impossible.")

    dist = ROOT / "dist"
    work = ROOT / "build" / "pyinstaller"
    spec = ROOT / "build"

    command: list[str] = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--onefile",
        "--windowed",
        "--name",
        "AASR-IDS",
        "--paths",
        str(ROOT / "src"),
        "--distpath",
        str(dist),
        "--workpath",
        str(work),
        "--specpath",
        str(spec),
        "--log-level",
        "WARN",
        *_add_data_args(),
    ]
    if clean:
        command.append("--clean")
    for relative in RUNTIME_HOOKS:
        hook = ROOT / relative
        if not hook.exists():
            raise SystemExit(f"Runtime hook introuvable : {hook}")
        command += ["--runtime-hook", str(hook)]
    for name in HIDDEN_IMPORTS:
        command += ["--hidden-import", name]
    for name in EXCLUDES:
        command += ["--exclude-module", name]
    command.append(str(ROOT / "scripts" / "gui_main.py"))

    print("Commande PyInstaller :")
    print("  " + " ".join(command))
    result = subprocess.run(command, cwd=str(ROOT))
    if result.returncode != 0:
        raise SystemExit(f"PyInstaller a echoue (code {result.returncode}).")

    exe = dist / "AASR-IDS.exe"
    if not exe.exists():
        candidates = sorted(dist.glob("AASR-IDS*"))
        if candidates:
            exe = candidates[0]
    if not exe.exists():
        raise SystemExit(f"Executable introuvable dans {dist}.")
    return exe


def main() -> int:
    exe = build()
    size_mb = exe.stat().st_size / (1024 * 1024)
    print("")
    print(f"Executable construit : {exe}")
    print(f"Taille               : {size_mb:.1f} Mo")
    print(
        "L'executable embarque configuration, artefacts et echantillon ; "
        "il ecrit ses exports dans reports/ a cote de lui."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
