"""Schema d'architecture de deploiement (figure F17 du rapport).

Sortie purement documentaire : le schema est genere par code pour rester
versionne avec le projet, sans outil de dessin externe.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from ids.config import Config  # noqa: E402

BOX_COLOR = "#eef4fb"
EDGE_COLOR = "#28527a"
ACCENT = "#b5651d"
TEXT_COLOR = "#1b2a3a"


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str = BOX_COLOR,
    edgecolor: str = EDGE_COLOR,
    fontsize: float = 10,
    bold: bool = False,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.4,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=TEXT_COLOR,
        fontweight="bold" if bold else "normal",
        wrap=True,
    )


def _arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], *, dashed: bool = False) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.5,
            color=ACCENT if dashed else EDGE_COLOR,
            linestyle="--" if dashed else "-",
            shrinkA=2,
            shrinkB=2,
        )
    )


def draw_deployment_architecture(
    cfg: Config | None = None,
    path: str | Path | None = None,
    *,
    dpi: int = 150,
) -> Path:
    """Dessine la chaine ``SPAN -> capture -> CICFlowMeter -> inference -> SIEM``."""
    if path is None:
        reports = cfg.paths["figures"] if cfg is not None else Path("reports/figures")
        path = reports / "17_deployment_architecture.png"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(15, 7.2))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    ax.text(
        0.2,
        6.95,
        "Architecture de deploiement passif - AASR-IDS",
        fontsize=15,
        fontweight="bold",
        color=TEXT_COLOR,
        va="top",
    )

    width, height, y_top = 2.55, 1.15, 4.95
    xs = [0.35, 3.25, 6.15, 9.05, 11.95]
    labels = [
        "Trafic reseau\n(port miroir SPAN)",
        "Capture\nPF_RING / AF_PACKET",
        "CICFlowMeter\nagregation par flux",
        "FlowScorer\npreprocess + LightGBM\nseuil FPR cible",
        "SIEM\nalertes CEF / Syslog",
    ]
    for x, label in zip(xs, labels, strict=False):
        accent = x == xs[3]
        _box(
            ax,
            x,
            y_top,
            width,
            height,
            label,
            facecolor="#fdf1e5" if accent else BOX_COLOR,
            edgecolor=ACCENT if accent else EDGE_COLOR,
            fontsize=9.5,
            bold=accent,
        )

    for left, right in zip(xs[:-1], xs[1:], strict=False):
        _arrow(ax, (left + width, y_top + height / 2), (right, y_top + height / 2))

    # Artefacts, qualification et supervision sous la chaine.
    _box(
        ax,
        8.75,
        2.55,
        3.15,
        1.15,
        "Artefacts versionnes\nmodele + preprocesseur\n+ seuil + mapping",
        facecolor="#f4f4f4",
        fontsize=9,
    )
    _box(
        ax,
        12.0,
        2.55,
        2.65,
        1.15,
        "Supervision\nFPR, PSI/KL, latence,\ntaux d'alerte",
        facecolor="#f4f4f4",
        fontsize=9,
    )
    _box(
        ax,
        4.85,
        2.55,
        3.35,
        1.15,
        "Qualification humaine\ndes faux positifs\n-> nouveaux labels",
        facecolor="#f4f4f4",
        fontsize=9,
    )
    _arrow(ax, (9.55, 4.95), (9.55, 3.70), dashed=True)
    _arrow(ax, (12.55, 5.52), (13.55, 3.70), dashed=True)
    _arrow(ax, (8.20, 3.12), (8.75, 3.12), dashed=True)
    ax.text(9.65, 4.15, "charge", fontsize=8, color=ACCENT, ha="left")
    ax.text(13.15, 4.20, "alertes", fontsize=8, color=ACCENT, ha="left")

    # Bandeau de decision progressive.
    _box(
        ax,
        0.35,
        1.45,
        8.05,
        0.95,
        "Mode passif (recommande)  ->  pre-production miroir  ->  blocage cible",
        facecolor="#e8f2e8",
        edgecolor="#2f6b3a",
        fontsize=10.5,
        bold=True,
    )
    ax.text(
        0.35,
        0.85,
        "Le mode IPS n'est active qu'apres mesure du FPR reel, listes blanches "
        "et procedure de retrait.\nL'inference est stateless : le debit est limite "
        "par la capture et l'extraction, pas par le modele.",
        fontsize=9,
        color="#3d4a57",
        va="top",
    )

    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
