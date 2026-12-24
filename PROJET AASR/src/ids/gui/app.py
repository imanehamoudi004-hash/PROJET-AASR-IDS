"""Fenetre principale de l'interface de test (Tkinter).

L'interface ne contient aucune logique de modele : elle appelle les modules
``ids.deploy`` (inference, alertes) et ``ids.data`` (lecture CSV), exactement
comme la CLI. Trois usages :

1. **Analyse de flux** : charger un CSV CICFlowMeter, le scorer avec le modele
   et le seuil de production, afficher les alertes et exporter un CEF.
2. **Modele & artefacts** : verifier la presence et les metadonnees des
   artefacts (modele, preprocesseur, classes, variables, seuil).

Les traitements longs tournent dans un fil d'execution ; l'interface reste
reactive et les resultats remontent par une file protegee.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
import tkinter.font as tkfont
import traceback
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

from ids.config import Config
from ids.data.load import read_csv_robust
from ids.deploy.alerts import predictions_to_alerts, write_cef
from ids.deploy.inference import FlowScorer
from ids.gui import resources
from ids.labels import to_family_series

PALETTE = {
    "bg": "#f4f6f9",
    "panel": "#ffffff",
    "accent": "#28527a",
    "accent_dark": "#1b3a5a",
    "warn": "#b5651d",
    "ok": "#2f6b3a",
    "text": "#1b2a3a",
    "muted": "#5a6b7b",
}

NORMAL_FAMILY = "Normal"
MAX_TABLE_ROWS = 800
MASKED_VALUE = "N/A (masqué)"
ANTI_LEAKAGE_LEGEND = (
    "IP source / destination masquées par garde-fou anti-fuite : "
    "affiché « N/A (masqué) » lorsque l'identifiant est absent du flux."
)


# --------------------------------------------------------------------- helpers
def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _cell(value: Any) -> str:
    """Rend une valeur de cellule lisible (None/NaN -> chaine vide)."""
    if value is None:
        return ""
    try:
        if value != value:  # NaN
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none"} else text


def _display_cell(value: Any, placeholder: str = "N/A") -> str:
    """Affiche une valeur lisible ou un libellé explicite au lieu d'une cellule vide."""
    return _cell(value) or placeholder


def _severity(probability: Any, present: Any = None) -> str:
    """Sévérité d'affichage déterministe, dérivée de la probabilité d'attaque.

    Uniquement présentationnelle : elle n'intervient ni dans le scoring ni dans
    le seuil de décision. Si le flux fournit déjà une sévérité, elle est conservée.
    """
    existing = _cell(present)
    if existing:
        return existing
    try:
        proba = float(probability)
    except (TypeError, ValueError):
        return "N/A"
    if proba != proba:  # NaN
        return "N/A"
    if proba >= 0.99:
        return "Critique"
    if proba >= 0.90:
        return "Élevée"
    if proba >= 0.0:
        return "Moyenne"
    return "N/A"


def _binary_metrics(truth_attack: Any, is_alert: Any) -> dict[str, float]:
    """Metriques binaires attaque/alerte a partir de deux series booleennes."""
    import numpy as np

    attack = np.asarray(truth_attack, dtype=bool)
    alert = np.asarray(is_alert, dtype=bool)
    tp = int((attack & alert).sum())
    fp = int((~attack & alert).sum())
    fn = int((attack & ~alert).sum())
    tn = int((~attack & ~alert).sum())
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "fpr": fpr,
        "recall": recall,
        "precision": precision,
    }


def _per_family(truth: Any, is_alert: Any, attack_probability: Any) -> list[dict[str, Any]]:
    import numpy as np

    truth = np.asarray(truth).astype(str)
    is_alert = np.asarray(is_alert, dtype=bool)
    probability = np.asarray(attack_probability, dtype=float)
    rows: list[dict[str, Any]] = []
    for family in sorted(set(truth), key=lambda f: (f != NORMAL_FAMILY, f)):
        mask = truth == family
        support = int(mask.sum())
        alerts = int(is_alert[mask].sum())
        rows.append(
            {
                "family": family,
                "support": support,
                "alerts": alerts,
                "rate": alerts / support if support else 0.0,
                "mean_probability": float(probability[mask].mean()) if support else 0.0,
            }
        )
    return rows


# --------------------------------------------------------------------- fenetre
class IdsApp(tk.Tk):
    """Fenetre principale."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        super().__init__()
        self.title(f"{resources.APP_NAME} - {resources.APP_SUBTITLE}")
        self.geometry("1180x760")
        self.minsize(980, 640)
        self.configure(bg=PALETTE["bg"])

        self.cfg: Config = resources.load_app_config(config_path)
        self._tasks: queue.Queue[tuple[Callable[[Any], None], Any]] = queue.Queue()
        self._busy = False

        # Etat de la derniere analyse.
        self._last: dict[str, Any] | None = None
        self._scorer: FlowScorer | None = None
        self._scorer_threshold: float | None = None

        self._configure_style()
        self._build_header()
        self._build_tabs()
        self._build_statusbar()
        self.after(120, self._poll_tasks)
        self._refresh_model_tab()

    # ------------------------------------------------------------- style/UI
    def _configure_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:  # pragma: no cover - depend de la plateforme
            pass
        style.configure("TFrame", background=PALETTE["bg"])
        style.configure("Panel.TFrame", background=PALETTE["panel"])
        style.configure("TLabel", background=PALETTE["bg"], foreground=PALETTE["text"])
        style.configure("Panel.TLabel", background=PALETTE["panel"], foreground=PALETTE["text"])
        style.configure("PanelMuted.TLabel", background=PALETTE["panel"], foreground=PALETTE["muted"], font=("Segoe UI", 9))
        style.configure(
            "Title.TLabel",
            background=PALETTE["accent"],
            foreground="white",
            font=("Segoe UI", 18, "bold"),
        )
        style.configure(
            "Subtitle.TLabel",
            background=PALETTE["accent"],
            foreground="#dbe7f3",
            font=("Segoe UI", 10),
        )
        style.configure("TNotebook", background=PALETTE["bg"], borderwidth=0)
        style.configure("TNotebook.Tab", padding=(14, 8), font=("Segoe UI", 10))
        style.configure("TButton", font=("Segoe UI", 9), padding=(10, 5))
        style.configure("Accent.TButton", font=("Segoe UI", 9, "bold"), padding=(12, 6))
        style.configure("Head.TLabel", font=("Segoe UI", 11, "bold"), foreground=PALETTE["accent_dark"])
        style.configure("Metric.TLabel", font=("Segoe UI", 15, "bold"), foreground=PALETTE["accent_dark"])
        style.configure("Muted.TLabel", foreground=PALETTE["muted"], font=("Segoe UI", 9))
        style.configure("Treeview", rowheight=24, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    def _build_header(self) -> None:
        # Hauteur minimale calculée depuis les métriques réelles des polices :
        # la bannière suit l'échelle DPI Windows et peut grandir si le sous-titre
        # se replie, sans jamais rogner ni comprimer le texte.
        title_font = tkfont.Font(self, font=("Segoe UI", 18, "bold"))
        subtitle_font = tkfont.Font(self, font=("Segoe UI", 10))
        self._header_fonts = (title_font, subtitle_font)
        min_height = max(
            96,
            int(1.5 * (title_font.metrics("linespace") + subtitle_font.metrics("linespace"))) + 28,
        )

        header = tk.Frame(self, bg=PALETTE["accent"])
        header.pack(fill="x", side="top")
        header.grid_columnconfigure(0, weight=1)
        header.grid_rowconfigure(0, minsize=min_height, weight=1)

        inner = tk.Frame(header, bg=PALETTE["accent"])
        inner.grid(row=0, column=0, sticky="nsew", padx=18, pady=(12, 10))
        inner.grid_columnconfigure(0, weight=1)

        ttk.Label(inner, text=resources.APP_NAME, style="Title.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 4)
        )
        subtitle = ttk.Label(
            inner,
            text=resources.APP_SUBTITLE,
            style="Subtitle.TLabel",
            justify="left",
            wraplength=900,
        )
        subtitle.grid(row=1, column=0, sticky="w")

        def _reflow(event: tk.Event[tk.Frame] | None = None) -> None:
            available = (event.width if event is not None else inner.winfo_width()) - 36
            subtitle.configure(wraplength=max(320, available))

        inner.bind("<Configure>", _reflow, add="+")

    def _build_statusbar(self) -> None:
        bar = tk.Frame(self, bg="#e3e8ee", height=26)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)
        self.status_var = tk.StringVar(value="Pret.")
        tk.Label(
            bar,
            textvariable=self.status_var,
            bg="#e3e8ee",
            fg=PALETTE["muted"],
            font=("Segoe UI", 9),
            anchor="w",
        ).pack(fill="x", padx=12)

    def _build_tabs(self) -> None:
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=10)
        self._build_analyse_tab()
        self._build_model_tab()

    # -------------------------------------------------------------- onglet 1
    def _build_analyse_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(tab, text="Analyse de flux")

        controls = ttk.Frame(tab, style="Panel.TFrame", padding=12)
        controls.pack(fill="x")
        controls.columnconfigure(1, weight=1)

        ttk.Label(controls, text="Fichier de flux (CSV)", style="Panel.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        self.input_var = tk.StringVar()
        ttk.Entry(controls, textvariable=self.input_var).grid(
            row=0, column=1, sticky="ew", padx=8
        )
        ttk.Button(controls, text="Parcourir...", command=self._choose_file).grid(row=0, column=2)
        ttk.Button(controls, text="Echantillon de demo", command=self._use_sample).grid(
            row=0, column=3, padx=(6, 0)
        )

        ttk.Label(controls, text="Seuil de decision", style="Panel.TLabel").grid(
            row=1, column=0, sticky="w", pady=(10, 0)
        )
        self.threshold_var = tk.StringVar(value=self._default_threshold_text())
        ttk.Entry(controls, textvariable=self.threshold_var, width=12).grid(
            row=1, column=1, sticky="w", padx=8, pady=(10, 0)
        )
        ttk.Label(
            controls,
            text="(0-1 ; provient du point de fonctionnement de l'etape 5)",
            style="Muted.TLabel",
        ).grid(row=1, column=1, sticky="w", padx=(150, 0), pady=(10, 0))

        buttons = ttk.Frame(controls, style="Panel.TFrame")
        buttons.grid(row=2, column=0, columnspan=4, sticky="w", pady=(12, 0))
        self.analyse_button = ttk.Button(
            buttons, text="Analyser", style="Accent.TButton", command=self._analyse
        )
        self.analyse_button.pack(side="left")
        # Bouton CEF retiré de l'interface (logique d'export conservée).
        self.cef_button = ttk.Button(
            buttons, text="Exporter alertes CEF", command=self._export_cef, state="disabled"
        )

        metrics = ttk.Frame(tab, padding=(0, 12))
        metrics.pack(fill="x")
        self.metric_vars: dict[str, tk.StringVar] = {}
        for index, (key, label) in enumerate(
            [
                ("n_rows", "Flux analyses"),
                ("n_alerts", "Alertes"),
                ("fpr", "FPR"),
                ("recall", "Rappel d'attaque"),
                ("latency", "Latence (ms/flux)"),
            ]
        ):
            metrics.columnconfigure(index, weight=1)
            card = ttk.Frame(metrics, style="Panel.TFrame", padding=10)
            card.grid(row=0, column=index, sticky="nsew", padx=4)
            var = tk.StringVar(value="-")
            self.metric_vars[key] = var
            ttk.Label(card, textvariable=var, style="Metric.TLabel").pack(anchor="w")
            ttk.Label(card, text=label, style="Muted.TLabel").pack(anchor="w")

        tables = ttk.Panedwindow(tab, orient="horizontal")
        tables.pack(fill="both", expand=True)

        alerts_frame = ttk.Frame(tables, style="Panel.TFrame", padding=6)
        ttk.Label(alerts_frame, text="Alertes emises", style="Head.TLabel").pack(anchor="w")
        self.alerts_tree = self._make_tree(
            alerts_frame,
            columns=("family", "probability", "severity", "argmax", "src", "dst", "dpt"),
            headings={
                "family": "Famille",
                "probability": "Proba attaque",
                "severity": "Severite",
                "argmax": "Classe argmax",
                "src": "IP source",
                "dst": "IP destination",
                "dpt": "Port dest.",
            },
            widths={"family": 110, "probability": 100, "severity": 90, "argmax": 110, "src": 130, "dst": 130, "dpt": 80},
        )
        self._attach_heading_tooltip(
            self.alerts_tree,
            {
                "severity": "Sévérité d'affichage déduite de la probabilité d'attaque : Critique ≥ 0,99 ; Élevée ≥ 0,90 ; Moyenne sinon.",
                "src": ANTI_LEAKAGE_LEGEND,
                "dst": ANTI_LEAKAGE_LEGEND,
            },
        )
        ttk.Label(
            alerts_frame,
            text=f"IP source / destination : « {MASKED_VALUE} » si absentes (garde-fou anti-fuite).",
            style="PanelMuted.TLabel",
            justify="left",
            wraplength=520,
        ).pack(anchor="w", pady=(6, 0))
        tables.add(alerts_frame, weight=3)

        family_frame = ttk.Frame(tables, style="Panel.TFrame", padding=6)
        ttk.Label(family_frame, text="Taux d'alerte par famille", style="Head.TLabel").pack(
            anchor="w"
        )
        self.family_tree = self._make_tree(
            family_frame,
            columns=("family", "support", "alerts", "rate", "mean"),
            headings={
                "family": "Famille",
                "support": "Support",
                "alerts": "Alertes",
                "rate": "Taux",
                "mean": "Proba moy.",
            },
            widths={"family": 110, "support": 70, "alerts": 70, "rate": 70, "mean": 80},
        )
        tables.add(family_frame, weight=2)

    def _make_tree(
        self,
        parent: ttk.Frame,
        *,
        columns: tuple[str, ...],
        headings: dict[str, str],
        widths: dict[str, int],
    ) -> ttk.Treeview:
        container = ttk.Frame(parent)
        container.pack(fill="both", expand=True, pady=(4, 0))
        tree = ttk.Treeview(container, columns=columns, show="headings", height=14)
        for column in columns:
            tree.heading(column, text=headings.get(column, column))
            tree.column(column, width=widths.get(column, 90), anchor="w", stretch=True)
        scroll = ttk.Scrollbar(container, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        return tree

    def _attach_heading_tooltip(self, tree: ttk.Treeview, tooltips: dict[str, str]) -> None:
        """Info-bulle explicative au survol d'un en-tête de colonne."""
        tip = tk.Toplevel(self, bd=1, relief="solid", bg="#fffbe6", padx=8, pady=5)
        tip.wm_overrideredirect(True)
        tip.wm_withdraw()
        label = tk.Label(
            tip,
            text="",
            bg="#fffbe6",
            fg=PALETTE["text"],
            font=("Segoe UI", 9),
            justify="left",
            wraplength=320,
        )
        label.pack()
        columns = list(tree["columns"])

        def show(event: tk.Event[ttk.Treeview]) -> None:
            if tree.identify_region(event.x, event.y) != "heading":
                tip.wm_withdraw()
                return
            try:
                column = columns[int(tree.identify_column(event.x).lstrip("#")) - 1]
            except (ValueError, IndexError):
                tip.wm_withdraw()
                return
            text = tooltips.get(column)
            if not text:
                tip.wm_withdraw()
                return
            label.configure(text=text)
            tip.wm_geometry(f"+{event.x_root + 12}+{event.y_root + 20}")
            tip.wm_deiconify()

        tree.bind("<Motion>", show, add="+")
        tree.bind("<Leave>", lambda _event: tip.wm_withdraw(), add="+")

    # -------------------------------------------------------------- onglet 2
    def _build_model_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(tab, text="Modele & artefacts")

        info = ttk.Frame(tab, style="Panel.TFrame", padding=12)
        info.pack(fill="x")
        self.model_info_var = tk.StringVar(value="Chargement...")
        ttk.Label(info, text="Configuration du modele", style="Head.TLabel").pack(anchor="w")
        ttk.Label(
            info, textvariable=self.model_info_var, style="Panel.TLabel", justify="left"
        ).pack(anchor="w", pady=(6, 0))

        ttk.Button(info, text="Rafraichir", command=self._refresh_model_tab).pack(
            anchor="w", pady=(10, 0)
        )

        table_frame = ttk.Frame(tab, style="Panel.TFrame", padding=12)
        table_frame.pack(fill="both", expand=True, pady=(12, 0))
        ttk.Label(table_frame, text="Artefacts", style="Head.TLabel").pack(anchor="w")
        self.artifact_tree = self._make_tree(
            table_frame,
            columns=("label", "exists", "size", "path"),
            headings={
                "label": "Artefact",
                "exists": "Present",
                "size": "Taille (Ko)",
                "path": "Chemin",
            },
            widths={"label": 190, "exists": 80, "size": 90, "path": 520},
        )

    # ----------------------------------------------------------- utilitaires
    def _default_threshold_text(self) -> str:
        summary = resources.evaluation_summary()
        op = (summary.get("operating_point") or {})
        value = op.get("threshold")
        if value is None:
            value = self.cfg.get("evaluation.threshold_default", 0.5)
        try:
            return f"{float(value):.4g}"
        except Exception:
            return "0.5"

    def _set_status(self, message: str) -> None:
        self.status_var.set(message)

    def _set_busy(self, busy: bool, message: str | None = None) -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        self.analyse_button.configure(state=state)
        # Le bouton CEF reste indisponible pendant un traitement, et n'est
        # réactivé à la fin que s'il y a un résultat exportable.
        if busy:
            self.cef_button.configure(state="disabled")
        else:
            has_alerts = bool(self._last and int(self._last.get("n_alerts", 0)) > 0)
            self.cef_button.configure(state="normal" if has_alerts else "disabled")
        if message:
            self._set_status(message)

    def _choose_file(self) -> None:
        try:
            initial = str(resources.output_root())
            path = filedialog.askopenfilename(
                title="Choisir un CSV de flux",
                filetypes=[("CSV", "*.csv"), ("Tous les fichiers", "*.*")],
                initialdir=initial if Path(initial).exists() else str(Path.home()),
            )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(resources.APP_NAME, f"Impossible d'ouvrir le sélecteur de fichier :\n{exc}")
            return
        if path:
            self.input_var.set(path)

    def _use_sample(self) -> None:
        try:
            sample = resources.sample_csv()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(resources.APP_NAME, f"Impossible de localiser l'échantillon de démo :\n{exc}")
            return
        if sample is None:
            messagebox.showwarning(
                resources.APP_NAME,
                "Aucun échantillon de démo trouvé (data/samples/cicids_sample.csv).",
            )
            return
        sample_path = Path(sample)
        if not sample_path.exists() or not sample_path.is_file():
            messagebox.showerror(resources.APP_NAME, f"Échantillon introuvable ou invalide :\n{sample_path}")
            return
        self.input_var.set(str(sample_path))
        self._set_status(f"Échantillon chargé : {sample_path}")

    def _browse_output(self) -> Path:
        folder = resources.deployment_output_dir()
        return folder

    def _clear_results(self) -> None:
        for tree in (self.alerts_tree, self.family_tree):
            for item in tree.get_children():
                tree.delete(item)
        for var in self.metric_vars.values():
            var.set("-")
        self._last = None
        self.cef_button.configure(state="disabled")

    def _set_metric(self, key: str, value: str) -> None:
        var = self.metric_vars.get(key)
        if var is not None:
            var.set(value)

    def _update_metrics(
        self,
        summary: dict[str, Any] | None,
        n_rows: int,
        n_alerts: int,
        latency_ms_per_flow: float | None = None,
    ) -> None:
        summary = summary or {}
        try:
            rows = int(n_rows)
        except Exception:
            rows = 0
        try:
            alerts = int(n_alerts)
        except Exception:
            alerts = 0
        self._set_metric("n_rows", str(rows))
        self._set_metric("n_alerts", str(alerts))
        fpr = summary.get("binary_fpr")
        rec = summary.get("binary_recall")
        self._set_metric("fpr", _fmt(fpr) if fpr is not None else "n/a")
        self._set_metric("recall", _fmt(rec) if rec is not None else "n/a")
        self._set_metric(
            "latency",
            f"{float(latency_ms_per_flow):.4f}" if latency_ms_per_flow is not None else "n/a",
        )

    def _populate_table(self, tree: ttk.Treeview, rows: list[dict[str, Any]], columns: list[str]) -> None:
        for item in tree.get_children():
            tree.delete(item)
        if not isinstance(rows, (list, tuple)):
            return
        for row in rows[:MAX_TABLE_ROWS]:
            data = row if isinstance(row, dict) else {}
            values = [data.get(col, "") for col in columns]
            tree.insert("", "end", values=values)

    def _refresh_model_tab(self) -> None:
        summary = resources.evaluation_summary()
        op = summary.get("operating_point") or {}
        bm = summary.get("best_metrics") or {}
        lines = [
            f"Modèle : {summary.get('best_model', 'n/a')}",
            f"Origine des métriques : {summary.get('dataset_origin', 'n/a')}",
            f"Seuil (point de fonctionnement) : {op.get('threshold', 'n/a')} (règle={op.get('rule', 'n/a')}, cible FPR={op.get('target', 'n/a')})",
            f"FPR (test, seuil op.) : {_fmt(op.get('fpr'))} | Rappel attaque : {_fmt(op.get('recall'))} | Précision : {_fmt(op.get('precision'))}",
            f"F1 macro (test) : {_fmt(bm.get('f1_macro'))} | PR-AUC macro : {_fmt(bm.get('pr_auc_macro'))}",
        ]
        self.model_info_var.set("\n".join(lines))

        rows = []
        for item in resources.artifact_rows():
            rows.append(
                {
                    "label": item["label"],
                    "exists": "oui" if item["exists"] else "NON",
                    "size": item["size_kb"],
                    "path": item["path"],
                }
            )
        self._populate_table(self.artifact_tree, rows, ["label", "exists", "size", "path"])

    # -------------------------------------------------------------- analyse
    def _get_scorer(self, threshold: float) -> FlowScorer:
        if self._scorer is None or self._scorer_threshold != threshold:
            self._scorer = FlowScorer.from_artifacts(cfg=self.cfg, threshold=threshold)
            self._scorer_threshold = threshold
        return self._scorer

    def _analyse(self) -> None:
        if self._busy:
            return
        raw_path = self.input_var.get().strip()
        if not raw_path:
            messagebox.showwarning(resources.APP_NAME, "Choisissez un fichier CSV de flux.")
            return
        path = Path(raw_path)
        if not path.exists():
            messagebox.showerror(resources.APP_NAME, f"Fichier introuvable :\n{path}")
            return
        if not path.is_file():
            messagebox.showerror(resources.APP_NAME, f"Le chemin sélectionné n'est pas un fichier CSV :\n{path}")
            return
        try:
            with path.open("rb"):
                pass
        except Exception as exc:
            messagebox.showerror(
                resources.APP_NAME,
                f"Fichier CSV inaccessible (verrouillé ou permissions insuffisantes) :\n{path}\n\nDétail : {exc}",
            )
            return
        try:
            threshold = float(self.threshold_var.get().strip().replace(",", "."))
        except Exception:
            messagebox.showerror(resources.APP_NAME, "Seuil invalide (nombre entre 0 et 1 attendu).")
            return
        if not (0.0 <= threshold <= 1.0):
            messagebox.showerror(resources.APP_NAME, "Le seuil doit être compris entre 0 et 1.")
            return

        self._set_busy(True, f"Analyse en cours : {path.name} ...")
        self._clear_results()

        def work() -> dict[str, Any]:
            frame = read_csv_robust(path)
            scorer = self._get_scorer(threshold)
            result = scorer.score_frame(frame)
            predictions = result.predictions
            meta = result.metadata

            truth_col = None
            for candidate in ("label_family", "Label", "label"):
                if candidate in frame.columns:
                    truth_col = candidate
                    break
            summary: dict[str, Any] = {}
            if truth_col is not None:
                family_map = self.cfg.get("labels.family_map", {}) or {}
                normal_labels = self.cfg.get("labels.normal_labels", ["BENIGN", "Benign", "Normal"])
                unknown_policy = self.cfg.get("data.unknown_label_policy", "other")
                raw_truth = frame[truth_col].astype(str)
                if truth_col == "label_family":
                    # Déjà une famille normalisée.
                    truth = raw_truth
                else:
                    try:
                        truth = to_family_series(
                            raw_truth,
                            family_map=family_map,
                            normal_labels=normal_labels,
                            unknown_policy=unknown_policy,
                        )
                    except TypeError:
                        # Compatibilité si la signature diffère.
                        truth = to_family_series(raw_truth, family_map)
                is_attack_true = truth.astype(str).ne(NORMAL_FAMILY)
                is_attack_pred = predictions["is_alert"].astype(bool)
                tp = int((is_attack_true & is_attack_pred).sum())
                fp = int((~is_attack_true & is_attack_pred).sum())
                fn = int((is_attack_true & ~is_attack_pred).sum())
                tn = int((~is_attack_true & ~is_attack_pred).sum())
                summary["binary_fpr"] = fp / (fp + tn) if (fp + tn) else None
                summary["binary_recall"] = tp / (tp + fn) if (tp + fn) else None
                summary["has_ground_truth"] = True
            else:
                summary["has_ground_truth"] = False

            alerts = predictions[predictions["is_alert"] == True].copy()  # noqa: E712
            alert_rows = []
            for _, row in alerts.head(MAX_TABLE_ROWS).iterrows():
                alert_rows.append(
                    {
                        "family": row.get("alert_family", row.get("predicted_family", "")),
                        "probability": _fmt(row.get("attack_probability")),
                        "severity": _severity(
                            row.get("attack_probability"), row.get("severity")
                        ),
                        "argmax": _display_cell(row.get("predicted_family")),
                        "src": _display_cell(
                            row.get("Source IP", row.get("src_ip", "")), MASKED_VALUE
                        ),
                        "dst": _display_cell(
                            row.get("Destination IP", row.get("dst_ip", "")), MASKED_VALUE
                        ),
                        "dpt": _display_cell(row.get("Destination Port", row.get("dst_port", ""))),
                    }
                )

            fam_rows = []
            try:
                if len(predictions) > 0 and "predicted_family" in predictions.columns:
                    n_total = len(predictions)
                    is_alert = predictions["is_alert"].astype(bool) if "is_alert" in predictions.columns else None
                    proba = predictions["attack_probability"] if "attack_probability" in predictions.columns else None
                    for name, group in predictions.groupby("predicted_family", observed=True):
                        support = int(len(group))
                        n_group_alerts = int(group["is_alert"].astype(bool).sum()) if is_alert is not None else 0
                        mean_p = _fmt(float(proba.loc[group.index].mean())) if proba is not None else "n/a"
                        fam_rows.append(
                            {
                                "family": str(name),
                                "support": support,
                                "alerts": n_group_alerts,
                                "rate": f"{(n_group_alerts / max(support, 1)):.2%}",
                                "mean": mean_p,
                            }
                        )
            except Exception:
                fam_rows = []

            return {
                "predictions": predictions,
                "alerts": alerts,
                "alert_rows": alert_rows,
                "family_rows": fam_rows,
                "summary": summary,
                "n_rows": len(predictions),
                "n_alerts": int(predictions["is_alert"].sum()) if "is_alert" in predictions.columns else len(alerts),
                "latency_ms_per_flow": result.latency_ms_per_flow,
                "threshold": threshold,
                "source": str(path),
                "model_name": meta.model_name,
                "dataset_origin": meta.dataset_origin,
            }

        def on_success(payload: dict[str, Any]) -> None:
            payload = payload if isinstance(payload, dict) else {}
            n_rows = payload.get("n_rows", 0)
            n_alerts = payload.get("n_alerts", 0)
            summary = payload.get("summary") or {}
            latency = payload.get("latency_ms_per_flow")
            threshold = payload.get("threshold", 0.0)
            try:
                self._set_busy(False)
                self._last = payload
                self._update_metrics(summary, n_rows, n_alerts, latency)
                self._populate_table(
                    self.alerts_tree,
                    payload.get("alert_rows", []),
                    ["family", "probability", "severity", "argmax", "src", "dst", "dpt"],
                )
                self._populate_table(
                    self.family_tree,
                    payload.get("family_rows", []),
                    ["family", "support", "alerts", "rate", "mean"],
                )
                self.cef_button.configure(state="normal" if int(n_alerts or 0) > 0 else "disabled")
                gt = " (vérité terrain détectée)" if summary.get("has_ground_truth") else ""
                lat_txt = f"{float(latency):.3f}" if latency is not None else "n/a"
                self._set_status(
                    f"Analyse terminée : {n_rows} flux, {n_alerts} alerte(s), "
                    f"latence {lat_txt} ms/flux, seuil={threshold}{gt}."
                )
            except Exception as exc:  # noqa: BLE001 - dernier garde-fou d'affichage
                self._set_busy(False)
                self._set_status("Erreur pendant l'affichage des résultats.")
                messagebox.showerror(
                    resources.APP_NAME,
                    f"Impossible d'afficher les résultats de l'analyse :\n{exc}",
                )

        def on_error(exc: Exception) -> None:
            self._set_busy(False)
            self._set_status("Erreur pendant l'analyse.")
            messagebox.showerror(resources.APP_NAME, f"Analyse impossible :\n{exc}")

        self._submit(work, on_success, on_error)

    def _export_cef(self) -> None:
        if self._busy:
            return
        if not self._last:
            messagebox.showinfo(resources.APP_NAME, "Aucune analyse à exporter.")
            return
        alerts = self._last.get("alerts")
        if alerts is None or len(alerts) == 0:
            messagebox.showinfo(resources.APP_NAME, "Aucune alerte à exporter.")
            return
        try:
            out_dir = self._browse_output()
        except Exception as exc:
            messagebox.showerror(
                resources.APP_NAME,
                f"Dossier d'export CEF invalide ou inaccessible :\n{exc}",
            )
            return

        out_path = out_dir / "alerts.cef"
        # Garde-fou : vérifier que le dossier est inscriptible / pas verrouillé.
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            probe = out_dir / ".write_probe"
            with probe.open("w", encoding="utf-8") as fh:
                fh.write("")
            try:
                probe.unlink()
            except Exception:
                pass
        except Exception as exc:
            messagebox.showerror(
                resources.APP_NAME,
                f"Impossible d'écrire dans le dossier d'export CEF (verrouillé ou permissions insuffisantes) :\n{out_dir}\n\nDétail : {exc}",
            )
            return

        payload_snapshot = {
            "predictions": self._last.get("predictions", alerts),
            "model_name": self._last.get("model_name", "model"),
            "threshold": float(self._last.get("threshold", 0.5)),
            "dataset_origin": self._last.get("dataset_origin", "unknown"),
            "out_path": out_path,
        }

        self._set_busy(True, f"Export CEF en cours : {out_path.name} ...")

        def work() -> dict[str, Any]:
            alert_records = predictions_to_alerts(
                payload_snapshot["predictions"],
                model_name=payload_snapshot["model_name"],
                threshold=payload_snapshot["threshold"],
                dataset_origin=payload_snapshot["dataset_origin"],
            )
            write_cef(alert_records, payload_snapshot["out_path"])
            return {"out_path": str(payload_snapshot["out_path"]), "count": len(alert_records)}

        def on_success(result: dict[str, Any]) -> None:
            self._set_busy(False)
            out = result["out_path"]
            self._set_status(f"Alertes CEF exportées : {out}")

        def on_error(exc: Exception) -> None:
            self._set_busy(False)
            self._set_status("Erreur pendant l'export CEF.")
            messagebox.showerror(resources.APP_NAME, f"Export CEF impossible :\n{exc}")

        self._submit(work, on_success, on_error)

    # ----------------------------------------------------------- threading
    def _submit(
        self,
        work: Callable[[], Any],
        on_success: Callable[[Any], None],
        on_error: Callable[[Exception], None],
    ) -> None:
        def runner() -> None:
            try:
                result = work()
                self._tasks.put((on_success, result))
            except Exception as exc:  # noqa: BLE001
                self._tasks.put((on_error, exc))

        threading.Thread(target=runner, daemon=True).start()

    def _poll_tasks(self) -> None:
        try:
            while True:
                callback, payload = self._tasks.get_nowait()
                try:
                    callback(payload)
                except Exception as exc:  # noqa: BLE001 - ne jamais bloquer la boucle UI
                    # Garde-fou : un callback défaillant ne doit pas geler l'UI.
                    try:
                        self._set_busy(False)
                    except Exception:
                        self._busy = False
                    try:
                        self._set_status("Erreur interne UI (callback).")
                        messagebox.showerror(
                            resources.APP_NAME,
                            f"Erreur interne pendant la mise à jour de l'interface :\n{exc}",
                        )
                    except Exception:
                        pass
        except queue.Empty:
            pass
        except Exception:
            # Ne jamais perdre la replanification.
            pass
        finally:
            try:
                self.after(120, self._poll_tasks)
            except Exception:
                # Dernier recours : ne pas faire planter le thread Tk.
                pass

HELP_TEXT = """AASR-IDS - interface de demo (Analyse de flux + artefacts)."""


def launch(config_path: str | Path | None = None) -> int:
    """Ouvre l'interface et rend la main a la fermeture de la fenetre."""
    try:
        app = IdsApp(config_path=config_path)
    except Exception as exc:  # noqa: BLE001 - message clair en cas d'echec au demarrage
        traceback.print_exc()
        try:
            messagebox.showerror(resources.APP_NAME, f"Demarrage impossible :\n{exc}")
        except Exception:  # pragma: no cover - pas de display
            pass
        return 1
    app.mainloop()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(launch())
