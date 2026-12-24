"""Runtime hook PyInstaller, execute avant le script principal du bundle.

Objectif : garantir qu'un **seul** runtime natif Microsoft est charge dans
l'executable (OpenMP ``vcomp140`` et bibliotheque C++ ``msvcp140``).

Pourquoi
--------
Dans l'environnement de developpement, scikit-learn est importe avant LightGBM.
Le fichier ``sklearn/_distributor_init.py`` charge alors ``sklearn/.libs/
vcomp140.dll`` et ``sklearn/.libs/msvcp140.dll`` par chemin absolu ; plus tard,
``lib_lightgbm.dll`` importe ``VCOMP140.DLL`` par nom et le chargeur Windows
reutilise le module deja en memoire (recherche par nom de base). Un seul runtime
OpenMP est donc actif.

Dans l'executable PyInstaller ``onefile``, l'ordre est inverse : LightGBM est
charge en premier (au chargement du modele) et lie son OpenMP a
``_MEIPASS/VCOMP140.DLL`` (copie de System32). scikit-learn charge ensuite sa
propre copie de ``vcomp140.dll`` par chemin absolu : **deux runtimes OpenMP**
coexistent, et la prediction LightGBM plante
(``access violation reading 0x0`` dans ``LGBM_BoosterPredictForMat``).

Ce hook importe scikit-learn au demarrage, avant tout import de LightGBM, ce
qui reproduit la configuration de developpement qui fonctionne.
"""

from __future__ import annotations

import ctypes
import os
import sys


def _preload() -> None:
    if not getattr(sys, "frozen", False):
        return
    base = getattr(sys, "_MEIPASS", None)
    if not base:
        return

    # Equivalent de sklearn/__init__.py : evite les erreurs "OpenMP duplique".
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")

    # Voie nominale : importer scikit-learn execute sklearn/_distributor_init.py
    # qui charge sklearn/.libs/{vcomp140,msvcp140}.dll par chemin absolu.
    try:
        import sklearn  # noqa: F401
        import sklearn._distributor_init  # noqa: F401

        return
    except Exception:  # noqa: BLE001 - repli explicite ci-dessous
        pass

    # Repli : charger directement les deux runtimes du paquet scikit-learn.
    libs = os.path.join(base, "sklearn", ".libs")
    for name in ("vcomp140.dll", "msvcp140.dll"):
        candidate = os.path.join(libs, name)
        if os.path.exists(candidate):
            try:
                ctypes.WinDLL(candidate)
            except OSError:
                pass


_preload()
