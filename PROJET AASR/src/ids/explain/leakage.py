"""Experience de fuite controlee et de generalisation (etape 6).

Deux experiences sont menees sur **le meme split** que le pipeline principal,
afin d'isoler l'effet des variables :

1. **Fuite controlee** : on ajoute ``Source IP``, ``Destination IP``,
   ``Source Port`` et ``Timestamp`` (et des derivees heure/jour), exclus par le
   nettoyage. Si les identifiants sont correles au scenario de capture, le score
   de test s'envole : le modele memorise le banc d'essai au lieu d'apprendre
   l'attaque. Deux configurations intermediaires (reseau seul, temps seul)
   isolent la source de l'inflation. Un **controle positif artificiel** (variable
   construite a partir du label) verifie que le protocole detecte bien une fuite.
2. **Generalisation temporelle** : on rejoue le split par jour de capture
   (``StratifiedGroupKFold`` sur les jours) et on compare au split aleatoire.

Sur le jeu **SYNTHETIQUE_DEMO**, les IP et ports sources sont tires au hasard,
mais les timestamps sont attribues par ordre croissant alors que les classes sont
concatenees par blocs : ils sont donc correles au label. L'experience mesure cet
effet et sert de demonstration de fuite temporelle. Sur CIC-IDS2017 reel, les
memes identifiants sont correles au jour et au scenario de capture.
"""

from __future__ import annotations

import ipaddress
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402

from ids.config import Config  # noqa: E402
from ids.features.preprocess import build_preprocessor  # noqa: E402
from ids.features.split import split_dataset  # noqa: E402
from ids.models.evaluate import align_probabilities, compute_metrics  # noqa: E402
from ids.utils import hash_rows, load_json, save_json  # noqa: E402

LOGGER = logging.getLogger(__name__)


# ------------------------------------------------------------------ metadonnees
def _raw_combined_path(cfg: Config) -> Path:
    candidates = sorted(cfg.paths["interim"].glob("raw_combined_*.parquet"))
    if not candidates:
        raise FileNotFoundError(
            "Aucun cache brut dans data/interim/. Lancez scripts/run_preprocess.py "
            "ou scripts/run_all.py pour reconstruire les donnees."
        )
    return candidates[-1]


def _ip_to_int(value: Any) -> float:
    try:
        return float(int(ipaddress.IPv4Address(str(value))))
    except (ValueError, TypeError):
        return float("nan")


def attach_metadata(cfg: Config) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Rejoint IP/port/timestamp bruts aux splits *non transformes*.

    Le nettoyage supprime ces colonnes ; on les retrouve dans le cache brut et on
    les rattache par une empreinte des 74 features CIC. Les lignes conservees et
    le split restent donc exactement ceux du pipeline principal.
    """
    raw = pd.read_parquet(_raw_combined_path(cfg))
    feature_path = cfg.paths["artifacts"] / "feature_columns.json"
    features = [feature for feature in load_json(feature_path)["features"] if feature in raw.columns]
    if not features:
        raise ValueError("Aucune feature du modele trouvee dans le cache brut.")

    raw = raw.copy()
    raw[features] = raw[features].replace([np.inf, -np.inf], np.nan)
    metadata_columns = [
        column
        for column in ("Source IP", "Destination IP", "Source Port", "Timestamp")
        if column in raw.columns
    ]
    if not metadata_columns:
        raise ValueError("Le cache brut ne contient aucune colonne d'identifiant exploitable.")

    raw_meta = raw[metadata_columns].copy()
    raw_meta["_hash"] = hash_rows(raw, features)
    raw_meta = raw_meta.drop_duplicates("_hash", keep="first")

    frames: dict[str, pd.DataFrame] = {}
    for name in ("train", "val", "test"):
        path = cfg.paths["processed"] / f"{name}_raw.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Split brut manquant : {path}. Lancez l'etape 2.")
        frame = pd.read_parquet(path)
        frame["_hash"] = hash_rows(frame, features)
        merged = frame.merge(raw_meta, on="_hash", how="left", validate="many_to_one")
        missing = int(merged[metadata_columns[0]].isna().sum())
        if missing:
            LOGGER.warning(
                "%s : %d lignes sans metadonnees apres jointure (sur %d).",
                name,
                missing,
                len(merged),
            )
        frames[name] = merged.drop(columns=["_hash"])
    return frames, features


def add_identifier_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Ajoute des encodages numeriques des identifiants (IP, port, temps)."""
    out = frame.copy()
    added: list[str] = []
    for source, target in (("Source IP", "src_ip_int"), ("Destination IP", "dst_ip_int")):
        if source in out.columns:
            out[target] = out[source].map(_ip_to_int)
            added.append(target)
    if "Source Port" in out.columns:
        out["src_port_num"] = pd.to_numeric(out["Source Port"], errors="coerce")
        added.append("src_port_num")
    if "Timestamp" in out.columns:
        timestamps = pd.to_datetime(out["Timestamp"], errors="coerce")
        epoch = timestamps.astype("int64") / 1e9
        out["ts_epoch"] = epoch.where(timestamps.notna())
        out["ts_hour"] = timestamps.dt.hour
        day = timestamps.dt.normalize()
        out["ts_day_index"] = (day - day.min()).dt.days
        out["capture_day_ts"] = timestamps.dt.strftime("%Y-%m-%d")
        added.extend(["ts_epoch", "ts_hour", "ts_day_index"])
    return out, added


# --------------------------------------------------------------------- modeles
def _fit_and_score(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    classes: list[str],
    mapping: dict[str, int],
    cfg: Config,
    dataset_origin: str,
) -> dict[str, Any]:
    """Entraine un LightGBM rapide et mesure le test pour un jeu de variables."""
    if len(train) == 0 or len(test) == 0:
        raise ValueError("Split vide : impossible d'entrainer ou d'evaluer.")
    seed = int(cfg.get("project.random_state", 42))
    preprocessor = build_preprocessor(cfg, features)
    X_train = preprocessor.fit_transform(train[features].to_numpy(dtype=np.float64))
    X_test = preprocessor.transform(test[features].to_numpy(dtype=np.float64))
    y_train = train["label_family"].map(mapping).to_numpy(dtype=int)
    y_test = test["label_family"].map(mapping).to_numpy(dtype=int)

    model = LGBMClassifier(
        objective="multiclass",
        num_class=len(classes),
        n_estimators=int(cfg.get("explain.fast_estimators", 200)),
        learning_rate=float(cfg.get("explain.fast_learning_rate", 0.1)),
        num_leaves=int(cfg.get("explain.fast_num_leaves", 31)),
        class_weight="balanced",
        random_state=seed,
        n_jobs=int(cfg.get("models.n_jobs", -1)),
        verbosity=-1,
    )
    model.fit(X_train, y_train)
    proba = align_probabilities(model, X_test, len(classes))
    normal_id = classes.index("Normal") if "Normal" in classes else 0
    metrics = compute_metrics(y_test, proba.argmax(axis=1), proba, classes, normal_id)
    return {
        "f1_macro": metrics["f1_macro"],
        "f1_weighted": metrics["f1_weighted"],
        "accuracy": metrics["accuracy"],
        "pr_auc_macro": metrics["pr_auc_macro"],
        "binary_fpr": metrics["binary_fpr"],
        "binary_recall": metrics["binary_recall"],
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "dataset_origin": dataset_origin,
    }


# --------------------------------------------------------------------- figures
def _save(fig: plt.Figure, path: Path, dpi: int = 150) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    LOGGER.info("Figure enregistree : %s", path.name)
    return path


def plot_leakage(results: pd.DataFrame, path: Path, dpi: int = 150) -> Path:
    frame = results.iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#c62828" if "oracle" in name else "#1565c0" for name in frame["configuration"]]
    ax.barh(frame["configuration"], frame["f1_macro"], color=colors, alpha=0.85)
    for position, value in enumerate(frame["f1_macro"]):
        ax.text(value + 0.004, position, f"{value:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 macro (test)")
    ax.set_title("Experience de fuite controlee et generalisation")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return _save(fig, path, dpi=dpi)


# ---------------------------------------------------------------------- rapport
def write_leakage_report(
    results: pd.DataFrame,
    split_report: dict[str, Any],
    dataset_origin: str,
    path: Path,
) -> Path:
    synthetic = dataset_origin == "SYNTHETIC_DEMO"

    def fmt(value: Any) -> str:
        return "n/a" if pd.isna(value) else f"{float(value):.4f}"

    lines = [
        "# Fuite controlee et generalisation - AASR-IDS",
        "",
        f"**Origine des donnees** : `{dataset_origin}`",
        "",
        "| Configuration | Variables | F1 macro | Delta F1 | F1 weighted | PR-AUC | FPR | Rappel |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, row in results.iterrows():
        lines.append(
            f"| {row['configuration']} | {int(row['n_features'])} | "
            f"{fmt(row['f1_macro'])} | {fmt(row.get('delta_f1_vs_propre'))} | "
            f"{fmt(row['f1_weighted'])} | {fmt(row['pr_auc_macro'])} | "
            f"{fmt(row['binary_fpr'])} | {fmt(row['binary_recall'])} |"
        )
    lines.extend(
        [
            "",
            "## Lecture",
            "",
            "- `pipeline_propre` : variables retenues par l'etape 3, sans IP ni timestamp.",
            "- `avec_identifiants` : ajout de `Source IP`, `Destination IP`, `Source Port`,",
            "  `Timestamp` et de leurs derivees (heure, jour, epoch). Une hausse du score",
            "  signale une fuite par memorisation du scenario de capture.",
            "- `avec_ip_port` et `avec_timestamp` : memes ajouts, mais separes. Ils",
            "  designent la source de l'inflation (reseau ou temps de capture).",
            "- `sans_variables_sensibles` : retrait de `Destination Port` et",
            "  `Init_Win_bytes_*`, pour estimer le plancher de performance.",
            "- `controle_positif_oracle` : variable artificielle construite a partir du",
            "  label. Elle **doit** produire un score proche de 1 : c'est le temoin que",
            "  le protocole est capable de detecter une fuite.",
            "- `split_par_jour` : rejeu du split par jour de capture, pour mesurer la",
            "  generalisation temporelle.",
            "",
        ]
    )
    if synthetic:
        lines.extend(
            [
                "> **Jeu synthetique** : les IP et ports sources sont aleatoires, mais les",
                "> timestamps sont attribues par ordre croissant alors que les classes sont",
                "> generees par blocs. Les variables temporelles (`ts_epoch`, `ts_day_index`)",
                "> sont donc correlees au label : `avec_timestamp` doit se distinguer de",
                "> `pipeline_propre`, alors que `avec_ip_port` doit rester proche du socle.",
                "> Cette configuration reproduit, a petite echelle, la fuite temporelle des",
                "> captures CIC-IDS2017. Un ecart de quelques points seulement sur les",
                "> classes rares releve du bruit d'echantillonnage ; c'est le controle",
                "> positif (`controle_positif_oracle`) qui valide la sensibilite du test.",
                "",
            ]
        )
    lines.extend(
        [
            "## Split par jour",
            "",
            f"- Strategie effective : `{split_report.get('effective_strategy')}`",
            f"- Lignes train / test : {split_report.get('train_rows')} / {split_report.get('test_rows')}",
            f"- Groupes train : {split_report.get('train_groups')}",
            f"- Groupes test : {split_report.get('test_groups')}",
            f"- Classes absentes du train : {split_report.get('classes_missing_in_train')}",
            f"- Repartition du test : {split_report.get('test_counts')}",
            "",
            "Une baisse du F1 macro en split par jour traduit une dependance au",
            "scenario de capture. Elle est plus honnete que le split aleatoire pour",
            "estimer la generalisation, mais elle peut retirer du train des classes",
            "presentes un seul jour (Web Attack, Bot dans CIC-IDS2017). Si un jour de",
            "test ne contient qu'une seule classe, le rappel d'attaque peut tomber a 0",
            "alors que l'accuracy reste elevee : c'est precisement le piege que le F1",
            "macro et le rappel d'attaque evitent.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Rapport de fuite ecrit : %s", path)
    return path


# ------------------------------------------------------------------------ main
def run_leakage_experiment(cfg: Config, dataset_origin: str = "unknown") -> dict[str, Any]:
    """Compare pipeline propre, identifiants, variables sensibles et split par jour."""
    frames, base_features = attach_metadata(cfg)
    mapping_payload = load_json(cfg.paths["artifacts"] / "label_mapping.json")
    mapping = {str(key): int(value) for key, value in mapping_payload["mapping"].items()}
    classes = list(mapping_payload["classes"])
    selected = load_json(cfg.paths["artifacts"] / "selected_features.json")
    selected_features = [
        feature for feature in selected.get("selected_features", []) if feature in frames["train"].columns
    ]
    if not selected_features:
        selected_features = [feature for feature in base_features if feature in frames["train"].columns]

    for name in frames:
        frames[name], identifier_features = add_identifier_features(frames[name])

    sensitive = [feature for feature in cfg.get("data.sensitive_columns", []) if feature in selected_features]
    network_identifiers = [
        feature
        for feature in identifier_features
        if feature in {"src_ip_int", "dst_ip_int", "src_port_num"}
    ]
    time_identifiers = [feature for feature in identifier_features if feature.startswith("ts_")]
    configs: dict[str, list[str]] = {
        "pipeline_propre": selected_features,
        "avec_identifiants": selected_features + identifier_features,
        "avec_ip_port": selected_features + network_identifiers,
        "avec_timestamp": selected_features + time_identifiers,
        "sans_variables_sensibles": [
            feature for feature in selected_features if feature not in sensitive
        ],
    }

    # Controle positif : variable oracle derivee du label (fuite volontaire).
    seed = int(cfg.get("project.random_state", 42))
    rng = np.random.default_rng(seed)
    for name in frames:
        codes = frames[name]["label_family"].map(mapping).to_numpy(dtype=float)
        frames[name]["oracle_fuite"] = codes + rng.normal(0.0, 0.15, size=len(frames[name]))
    configs["controle_positif_oracle"] = selected_features + ["oracle_fuite"]

    rows: list[dict[str, Any]] = []
    for name, features in configs.items():
        LOGGER.info("Experience de fuite : %s (%d variables)", name, len(features))
        metrics = _fit_and_score(
            frames["train"],
            frames["test"],
            features,
            classes,
            mapping,
            cfg,
            dataset_origin,
        )
        rows.append({"configuration": name, "n_features": len(features), **metrics})

    # Generalisation : split par jour de capture.
    cfg_group = cfg.copy()
    cfg_group.raw.setdefault("split", {})
    cfg_group.raw["split"]["strategy"] = "group"
    cfg_group.raw["split"]["group_column"] = "capture_day_ts"
    full = pd.concat([frames["train"], frames["val"], frames["test"]], ignore_index=True)
    group_split = split_dataset(full, selected_features, cfg_group)
    LOGGER.info(
        "Split par jour : train=%d, val=%d, test=%d",
        len(group_split.train),
        len(group_split.val),
        len(group_split.test),
    )
    if len(group_split.train) and len(group_split.test):
        metrics = _fit_and_score(
            group_split.train,
            group_split.test,
            selected_features,
            classes,
            mapping,
            cfg_group,
            dataset_origin,
        )
        rows.append(
            {
                "configuration": "split_par_jour",
                "n_features": len(selected_features),
                **metrics,
            }
        )
    else:  # pragma: no cover - cas degenere
        LOGGER.warning("Split par jour vide : comparaison temporelle ignoree.")

    results = pd.DataFrame(rows)
    baseline = float(results.loc[results["configuration"] == "pipeline_propre", "f1_macro"].iloc[0])
    results["delta_f1_vs_propre"] = results["f1_macro"] - baseline

    tables = cfg.paths["tables"]
    figures = cfg.paths["figures"]
    report_path = cfg.paths["models"] / "leakage_report.md"
    tables.mkdir(parents=True, exist_ok=True)
    results.to_csv(tables / "leakage_experiment.csv", index=False)
    save_json(
        {
            "dataset_origin": dataset_origin,
            "results": results.to_dict(orient="records"),
            "split_report": group_split.report,
        },
        tables / "leakage_experiment_summary.json",
    )
    plot_leakage(results, figures / "16_leakage_generalization.png", dpi=int(cfg.get("eda.figure_dpi", 150)))
    write_leakage_report(results, group_split.report, dataset_origin, report_path)

    LOGGER.info("Fuite controlee : %s", results[["configuration", "f1_macro"]].to_dict(orient="records"))
    return {
        "results": results,
        "split_report": group_split.report,
        "paths": {
            "results": tables / "leakage_experiment.csv",
            "summary": tables / "leakage_experiment_summary.json",
            "figure": figures / "16_leakage_generalization.png",
            "report": report_path,
        },
    }
