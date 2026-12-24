"""Acquisition des donnees : CSV reels ou jeu synthetique de demonstration.

Le projet doit pouvoir tourner de bout en bout *avant* le telechargement des
3 Go de CIC-IDS2017. On genere donc, en fallback, un CSV synthetique qui :

- reproduit le schema des 78 features CIC-IDS2017 (+ colonnes de metadonnees) ;
- reproduit les 15 libelles bruts et un desequilibre severe (~800:1) ;
- injecte volontairement les defauts a traiter : NaN, inf, doublons exacts,
  doublons avec labels contradictoires, colonnes redondantes.

Ce jeu sert uniquement a valider le pipeline et les tests. Il est explicitement
marque ``SYNTHETIC_DEMO`` dans les metadonnees et les rapports.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ids.config import Config
from ids.data.load import normalize_columns
from ids.utils import save_json

LOGGER = logging.getLogger(__name__)

# Les 78 features de CIC-IDS2017 (ordre officiel du fichier MachineLearningCSV).
CIC_FEATURE_COLUMNS: list[str] = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Fwd PSH Flags",
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "CWE Flag Count",
    "ECE Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Fwd Header Length.1",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "act_data_pkt_fwd",
    "min_seg_size_forward",
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
]

# Libelles bruts et proportions approximatives observees dans CIC-IDS2017.
RAW_CLASS_PROPORTIONS: dict[str, float] = {
    "BENIGN": 0.8000,
    "DoS Hulk": 0.0900,
    "DDoS": 0.0500,
    "PortScan": 0.0400,
    "DoS GoldenEye": 0.0040,
    "DoS Slowloris": 0.0020,
    "DoS Slowhttptest": 0.0020,
    "FTP-Patator": 0.0030,
    "SSH-Patator": 0.0020,
    "Web Attack – Brute Force": 0.0006,
    "Web Attack – XSS": 0.0003,
    "Web Attack – Sql Injection": 0.0001,
    "Bot": 0.0007,
    "Infiltration": 0.0001,
    "Heartbleed": 0.00003,
}

PROFILE_BY_LABEL: dict[str, str] = {
    "BENIGN": "Normal",
    "DoS Hulk": "DoS",
    "DDoS": "DoS",
    "PortScan": "PortScan",
    "DoS GoldenEye": "DoS",
    "DoS Slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "FTP-Patator": "Brute",
    "SSH-Patator": "Brute",
    "Web Attack – Brute Force": "Web",
    "Web Attack – XSS": "Web",
    "Web Attack – Sql Injection": "Web",
    "Bot": "Bot",
    "Infiltration": "Infiltration",
    "Heartbleed": "Heartbleed",
}

# Parametres par famille. Les durees sont en microsecondes (convention CIC).
PROFILES: dict[str, dict] = {
    "Normal": dict(
        dur=(10.0, 1.8), fwd_lam=5, bwd_lam=4, fwd_size=420, bwd_size=520,
        dports=(80, 443, 53, 22, 3389, 8080, 25, 110, 143, 993),
        syn=0.05, ack=0.75, psh=0.30, rst=0.02, urg=0.00,
        win_fwd=(8000, 65000), win_bwd=(8000, 65000),
        active=(8.0, 2.0), idle=(13.0, 2.0),
    ),
    "DoS": dict(
        dur=(7.0, 1.4), fwd_lam=280, bwd_lam=4, fwd_size=70, bwd_size=60,
        dports=(80,), syn=0.75, ack=0.15, psh=0.20, rst=0.05, urg=0.00,
        win_fwd=(0, 512), win_bwd=(0, 512),
        active=(12.0, 1.5), idle=(10.0, 2.0),
    ),
    "PortScan": dict(
        dur=(4.2, 1.2), fwd_lam=2, bwd_lam=1, fwd_size=8, bwd_size=8,
        dports=None, syn=0.95, ack=0.02, psh=0.02, rst=0.25, urg=0.00,
        win_fwd=(0, 1024), win_bwd=(0, 0),
        active=(4.0, 1.0), idle=(14.0, 2.0),
    ),
    "Brute": dict(
        dur=(8.2, 1.3), fwd_lam=24, bwd_lam=18, fwd_size=110, bwd_size=140,
        dports=(21, 22), syn=0.20, ack=0.85, psh=0.55, rst=0.04, urg=0.00,
        win_fwd=(2000, 30000), win_bwd=(2000, 30000),
        active=(9.0, 1.8), idle=(11.0, 2.0),
    ),
    "Web": dict(
        dur=(9.0, 1.6), fwd_lam=14, bwd_lam=12, fwd_size=320, bwd_size=520,
        dports=(80, 443, 8080), syn=0.05, ack=0.90, psh=0.65, rst=0.03, urg=0.00,
        win_fwd=(4000, 65000), win_bwd=(4000, 65000),
        active=(8.5, 1.8), idle=(11.5, 2.0),
    ),
    "Bot": dict(
        dur=(12.0, 2.0), fwd_lam=9, bwd_lam=7, fwd_size=160, bwd_size=210,
        dports=(8080, 443, 6667), syn=0.10, ack=0.80, psh=0.35, rst=0.02, urg=0.00,
        win_fwd=(1000, 20000), win_bwd=(1000, 20000),
        active=(5.0, 1.5), idle=(15.0, 1.5),
    ),
    "Infiltration": dict(
        dur=(13.0, 1.8), fwd_lam=90, bwd_lam=110, fwd_size=700, bwd_size=900,
        dports=(443, 80, 445), syn=0.05, ack=0.85, psh=0.40, rst=0.02, urg=0.00,
        win_fwd=(8000, 65000), win_bwd=(8000, 65000),
        active=(12.0, 2.2), idle=(9.0, 2.0),
    ),
    "Heartbleed": dict(
        dur=(8.0, 1.2), fwd_lam=7, bwd_lam=9, fwd_size=200, bwd_size=1400,
        dports=(443,), syn=0.05, ack=0.90, psh=0.45, rst=0.02, urg=0.00,
        win_fwd=(8000, 65000), win_bwd=(8000, 65000),
        active=(9.0, 1.5), idle=(10.0, 2.0),
    ),
}


def _allocate_counts(n_rows: int, min_per_class: int = 40) -> dict[str, int]:
    """Alloue des effectifs entiers, avec un minimum par classe pour l'EDA."""
    list(RAW_CLASS_PROPORTIONS)
    counts = {
        label: max(int(round(prop * n_rows)), min_per_class)
        for label, prop in RAW_CLASS_PROPORTIONS.items()
    }
    total = sum(counts.values())
    # Ajuste BENIGN pour retomber exactement sur n_rows si possible.
    counts["BENIGN"] = max(min_per_class, counts["BENIGN"] + (n_rows - total))
    return counts


def _sample_ports(rng: np.random.Generator, n: int, profile: dict) -> np.ndarray:
    if profile["dports"] is None:
        return rng.integers(1, 10000, size=n, endpoint=False)
    common = np.array(profile["dports"], dtype=int)
    ports = rng.choice(common, size=n).astype(int)
    # 15 % de ports hautes ephemeres pour eviter une separation trop artificielle.
    mask = rng.random(n) < 0.15
    ports[mask] = rng.integers(1024, 65535, size=mask.sum())
    return ports


def _generate_block(rng: np.random.Generator, label: str, n: int) -> pd.DataFrame:
    """Genere n flux synthetiques pour un libelle brut donne."""
    profile = PROFILES[PROFILE_BY_LABEL[label]]

    duration = rng.lognormal(*profile["dur"], size=n)
    duration = np.clip(duration, 1.0, 1.2e8)

    fwd_packets = rng.poisson(profile["fwd_lam"], size=n).astype(float) + 1
    bwd_packets = rng.poisson(profile["bwd_lam"], size=n).astype(float)

    fwd_size = rng.gamma(shape=2.0, scale=profile["fwd_size"] / 2.0, size=n)
    bwd_size = rng.gamma(shape=2.0, scale=profile["bwd_size"] / 2.0, size=n)

    total_fwd_bytes = fwd_packets * fwd_size
    total_bwd_bytes = bwd_packets * bwd_size
    total_packets = fwd_packets + bwd_packets
    total_bytes = total_fwd_bytes + total_bwd_bytes

    flow_bytes_s = total_bytes / (duration / 1e6)
    flow_packets_s = total_packets / (duration / 1e6)

    iat_mean = duration / np.maximum(total_packets, 1)
    iat_std = iat_mean * rng.lognormal(0.0, 0.7, size=n)
    iat_max = iat_mean * rng.lognormal(1.0, 0.8, size=n)
    iat_min = iat_mean * rng.uniform(0.01, 0.5, size=n)

    fwd_iat_total = duration * (fwd_packets / np.maximum(total_packets, 1))
    fwd_iat_mean = fwd_iat_total / np.maximum(fwd_packets, 1)
    fwd_iat_std = fwd_iat_mean * rng.lognormal(0.0, 0.6, size=n)
    fwd_iat_max = fwd_iat_mean * rng.lognormal(0.8, 0.6, size=n)
    fwd_iat_min = fwd_iat_mean * rng.uniform(0.01, 0.4, size=n)

    bwd_iat_total = duration - fwd_iat_total
    bwd_iat_mean = bwd_iat_total / np.maximum(bwd_packets, 1)
    bwd_iat_std = bwd_iat_mean * rng.lognormal(0.0, 0.6, size=n)
    bwd_iat_max = bwd_iat_mean * rng.lognormal(0.8, 0.6, size=n)
    bwd_iat_min = bwd_iat_mean * rng.uniform(0.01, 0.4, size=n)

    syn = rng.binomial(1, profile["syn"], size=n)
    ack = rng.binomial(1, profile["ack"], size=n)
    psh = rng.binomial(1, profile["psh"], size=n)
    rst = rng.binomial(1, profile["rst"], size=n)
    urg = rng.binomial(1, profile["urg"], size=n)
    fin = rng.binomial(1, 0.02, size=n)
    cwe = rng.binomial(1, 0.005, size=n)
    ece = rng.binomial(1, 0.005, size=n)

    fwd_header = 20.0 * fwd_packets + rng.normal(0, 4, size=n)
    bwd_header = 20.0 * bwd_packets + rng.normal(0, 4, size=n)

    fwd_len_max = fwd_size * rng.lognormal(0.0, 0.25, size=n)
    fwd_len_min = np.maximum(0, fwd_size * rng.uniform(0.05, 0.4, size=n))
    fwd_len_std = fwd_size * rng.uniform(0.05, 0.35, size=n)
    bwd_len_max = bwd_size * rng.lognormal(0.0, 0.25, size=n)
    bwd_len_min = np.maximum(0, bwd_size * rng.uniform(0.05, 0.4, size=n))
    bwd_len_std = bwd_size * rng.uniform(0.05, 0.35, size=n)

    packet_mean = total_bytes / np.maximum(total_packets, 1)
    packet_std = packet_mean * rng.uniform(0.05, 0.4, size=n)
    min_packet = np.minimum(fwd_len_min, bwd_len_min)
    max_packet = np.maximum(fwd_len_max, bwd_len_max)

    avg_fwd_seg = total_fwd_bytes / np.maximum(fwd_packets, 1)
    avg_bwd_seg = total_bwd_bytes / np.maximum(bwd_packets, 1)
    down_up = bwd_packets / np.maximum(fwd_packets, 1)

    win_fwd = rng.integers(profile["win_fwd"][0], profile["win_fwd"][1] + 1, size=n)
    win_bwd = rng.integers(profile["win_bwd"][0], profile["win_bwd"][1] + 1, size=n)

    active_mean = rng.lognormal(*profile["active"], size=n)
    active_std = active_mean * rng.uniform(0.1, 0.6, size=n)
    active_max = active_mean * rng.lognormal(0.4, 0.4, size=n)
    active_min = active_mean * rng.uniform(0.05, 0.5, size=n)
    idle_mean = rng.lognormal(*profile["idle"], size=n)
    idle_std = idle_mean * rng.uniform(0.1, 0.6, size=n)
    idle_max = idle_mean * rng.lognormal(0.4, 0.4, size=n)
    idle_min = idle_mean * rng.uniform(0.05, 0.5, size=n)

    # Les features "bulk" sont majoritairement nulles dans CIC-IDS2017.
    bulk_mask = rng.random(n) < 0.05
    fwd_bulk_bytes = np.where(bulk_mask, total_fwd_bytes / 10.0, 0.0)
    fwd_bulk_packets = np.where(bulk_mask, fwd_packets / 10.0, 0.0)
    fwd_bulk_rate = np.where(bulk_mask, flow_bytes_s / 10.0, 0.0)
    bwd_bulk_bytes = np.where(bulk_mask, total_bwd_bytes / 10.0, 0.0)
    bwd_bulk_packets = np.where(bulk_mask, bwd_packets / 10.0, 0.0)
    bwd_bulk_rate = np.where(bulk_mask, flow_bytes_s / 10.0, 0.0)

    dports = _sample_ports(rng, n, profile)

    data = {
        "Destination Port": dports,
        "Flow Duration": duration,
        "Total Fwd Packets": fwd_packets,
        "Total Backward Packets": bwd_packets,
        "Total Length of Fwd Packets": total_fwd_bytes,
        "Total Length of Bwd Packets": total_bwd_bytes,
        "Fwd Packet Length Max": fwd_len_max,
        "Fwd Packet Length Min": fwd_len_min,
        "Fwd Packet Length Mean": fwd_size,
        "Fwd Packet Length Std": fwd_len_std,
        "Bwd Packet Length Max": bwd_len_max,
        "Bwd Packet Length Min": bwd_len_min,
        "Bwd Packet Length Mean": bwd_size,
        "Bwd Packet Length Std": bwd_len_std,
        "Flow Bytes/s": flow_bytes_s,
        "Flow Packets/s": flow_packets_s,
        "Flow IAT Mean": iat_mean,
        "Flow IAT Std": iat_std,
        "Flow IAT Max": iat_max,
        "Flow IAT Min": iat_min,
        "Fwd IAT Total": fwd_iat_total,
        "Fwd IAT Mean": fwd_iat_mean,
        "Fwd IAT Std": fwd_iat_std,
        "Fwd IAT Max": fwd_iat_max,
        "Fwd IAT Min": fwd_iat_min,
        "Bwd IAT Total": bwd_iat_total,
        "Bwd IAT Mean": bwd_iat_mean,
        "Bwd IAT Std": bwd_iat_std,
        "Bwd IAT Max": bwd_iat_max,
        "Bwd IAT Min": bwd_iat_min,
        "Fwd PSH Flags": psh,
        "Bwd PSH Flags": rng.binomial(1, profile["psh"] * 0.5, size=n),
        "Fwd URG Flags": urg,
        "Bwd URG Flags": rng.binomial(1, 0.001, size=n),
        "Fwd Header Length": fwd_header,
        "Bwd Header Length": bwd_header,
        "Fwd Packets/s": fwd_packets / (duration / 1e6),
        "Bwd Packets/s": bwd_packets / (duration / 1e6),
        "Min Packet Length": min_packet,
        "Max Packet Length": max_packet,
        "Packet Length Mean": packet_mean,
        "Packet Length Std": packet_std,
        "Packet Length Variance": packet_std**2,
        "FIN Flag Count": fin,
        "SYN Flag Count": syn,
        "RST Flag Count": rst,
        "PSH Flag Count": psh,
        "ACK Flag Count": ack,
        "URG Flag Count": urg,
        "CWE Flag Count": cwe,
        "ECE Flag Count": ece,
        "Down/Up Ratio": down_up,
        "Average Packet Size": packet_mean,
        "Avg Fwd Segment Size": avg_fwd_seg,
        "Avg Bwd Segment Size": avg_bwd_seg,
        "Fwd Header Length.1": fwd_header,  # doublon exact volontaire
        "Fwd Avg Bytes/Bulk": fwd_bulk_bytes,
        "Fwd Avg Packets/Bulk": fwd_bulk_packets,
        "Fwd Avg Bulk Rate": fwd_bulk_rate,
        "Bwd Avg Bytes/Bulk": bwd_bulk_bytes,
        "Bwd Avg Packets/Bulk": bwd_bulk_packets,
        "Bwd Avg Bulk Rate": bwd_bulk_rate,
        "Subflow Fwd Packets": fwd_packets * rng.uniform(0.8, 1.0, size=n),
        "Subflow Fwd Bytes": total_fwd_bytes * rng.uniform(0.8, 1.0, size=n),
        "Subflow Bwd Packets": bwd_packets * rng.uniform(0.8, 1.0, size=n),
        "Subflow Bwd Bytes": total_bwd_bytes * rng.uniform(0.8, 1.0, size=n),
        "Init_Win_bytes_forward": win_fwd,
        "Init_Win_bytes_backward": win_bwd,
        "act_data_pkt_fwd": np.minimum(fwd_packets, rng.poisson(3, size=n)),
        "min_seg_size_forward": rng.integers(0, 64, size=n),
        "Active Mean": active_mean,
        "Active Std": active_std,
        "Active Max": active_max,
        "Active Min": active_min,
        "Idle Mean": idle_mean,
        "Idle Std": idle_std,
        "Idle Max": idle_max,
        "Idle Min": idle_min,
    }

    block = pd.DataFrame(data)
    block["Label"] = label
    return block


def _add_metadata_columns(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    n = len(df)
    src_ip = [f"192.168.10.{rng.integers(2, 254)}" for _ in range(n)]
    dst_ip = [f"10.0.{rng.integers(0, 8)}.{rng.integers(1, 254)}" for _ in range(n)]
    src_port = rng.integers(1024, 65535, size=n)
    start = pd.Timestamp("2017-07-03 08:00:00")
    offsets = np.sort(rng.integers(0, 5 * 24 * 3600, size=n))
    timestamps = [start + pd.Timedelta(seconds=int(s)) for s in offsets]

    meta = pd.DataFrame(
        {
            "Flow ID": [
                f"{sip}-{dip}-{sp}-{dp}-6"
                for sip, dip, sp, dp in zip(src_ip, dst_ip, src_port, df["Destination Port"], strict=False)
            ],
            "Source IP": src_ip,
            "Destination IP": dst_ip,
            "Source Port": src_port,
            "Timestamp": timestamps,
        }
    )
    return pd.concat([meta, df.reset_index(drop=True)], axis=1)


def generate_synthetic_dataset(
    path: str | Path,
    n_rows: int = 30000,
    seed: int = 42,
) -> Path:
    """Genere le CSV synthetique et un sidecar de metadonnees."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    counts = _allocate_counts(n_rows)
    LOGGER.info("Generation synthetique : %s lignes demandees", n_rows)
    blocks = []
    for label, count in counts.items():
        LOGGER.info("  - %-30s %6d", label, count)
        blocks.append(_generate_block(rng, label, count))

    df = pd.concat(blocks, ignore_index=True)
    df = _add_metadata_columns(df, rng)

    # Bruit multiplicatif realiste sur les variables continues uniquement :
    # les drapeaux binaires et le port de destination restent interpretables.
    flag_like = {
        "Destination Port",
        "Fwd PSH Flags",
        "Bwd PSH Flags",
        "Fwd URG Flags",
        "Bwd URG Flags",
        "FIN Flag Count",
        "SYN Flag Count",
        "RST Flag Count",
        "PSH Flag Count",
        "ACK Flag Count",
        "URG Flag Count",
        "CWE Flag Count",
        "ECE Flag Count",
    }
    continuous = [c for c in CIC_FEATURE_COLUMNS if c not in flag_like]
    noise = rng.lognormal(0.0, 0.08, size=(len(df), len(continuous)))
    df[continuous] = np.maximum(df[continuous].to_numpy() * noise, 0.0)

    # Doublons exacts (1.5 %) : ils gonfleraient artificiellement le test.
    n_dup = max(10, int(0.015 * len(df)))
    dup_idx = rng.choice(len(df), size=n_dup, replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)

    # Doublons de features avec label contradictoire (0.1 %) : label noise.
    attack_idx = df.index[df["Label"] != "BENIGN"].to_numpy()
    n_conflict = max(10, int(0.001 * len(df)))
    conflict_idx = rng.choice(attack_idx, size=min(n_conflict, len(attack_idx)), replace=False)
    conflicts = df.loc[conflict_idx].copy()
    conflicts["Label"] = "BENIGN"
    df = pd.concat([df, conflicts], ignore_index=True)

    # NaN epars (0.3 %) sur une selection de colonnes.
    nan_columns = [
        "Flow Bytes/s",
        "Flow Packets/s",
        "Flow IAT Mean",
        "Fwd IAT Mean",
        "Bwd IAT Mean",
        "Packet Length Mean",
        "Active Mean",
        "Idle Mean",
        "Init_Win_bytes_forward",
    ]
    n_nan = int(0.003 * len(df) * len(nan_columns))
    rows = rng.integers(0, len(df), size=n_nan)
    cols = rng.choice(nan_columns, size=n_nan)
    for column in nan_columns:
        mask = cols == column
        df.loc[df.index[rows[mask]], column] = np.nan

    # Valeurs infinies (0.2 %) : division par une duree nulle.
    inf_rows = rng.choice(len(df), size=max(5, int(0.002 * len(df))), replace=False)
    df.loc[df.index[inf_rows], "Flow Bytes/s"] = np.inf
    df.loc[df.index[inf_rows], "Flow Packets/s"] = np.inf

    # Melange final.
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df = normalize_columns(df)
    df.to_csv(path, index=False)

    metadata = {
        "seed": seed,
        "requested_rows": n_rows,
        "written_rows": int(len(df)),
        "columns": int(df.shape[1]),
        "class_counts": {str(k): int(v) for k, v in df["Label"].value_counts().items()},
        "injected_defects": {
            "exact_duplicates": n_dup,
            "conflicting_label_duplicates": int(len(conflicts)),
            "nan_cells": n_nan,
            "inf_rows": int(len(inf_rows)),
            "duplicate_column": "Fwd Header Length.1",
        },
        "warning": "SYNTHETIC_DEMO - ne pas utiliser pour des conclusions scientifiques.",
    }
    save_json(metadata, path.with_suffix(".meta.json"))
    LOGGER.info("Dataset synthetique ecrit : %s (%s lignes)", path, len(df))
    return path


def ensure_synthetic_dataset(cfg: Config, force: bool = False) -> Path:
    """Cree le jeu synthetique s'il n'existe pas deja."""
    path = cfg.paths["synthetic"]
    if path.exists() and not force:
        LOGGER.info("Jeu synthetique deja present : %s", path)
        return path
    n_rows = int(cfg.get("data.synthetic_rows", 30000))
    return generate_synthetic_dataset(path, n_rows=n_rows, seed=cfg.get("project.random_state", 42))


def find_raw_csvs(cfg: Config) -> list[Path]:
    """Liste les CSV presents dans data/raw/, en ignorant les fichiers caches."""
    raw_dir = cfg.paths["raw"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    pattern = cfg.get("data.raw_glob", "*.csv")
    files = sorted(p for p in raw_dir.glob(pattern) if p.is_file() and not p.name.startswith("."))
    if files:
        LOGGER.info("%d fichier(s) CSV trouve(s) dans %s", len(files), raw_dir)
    return files


def dataset_instructions() -> str:
    return (
        "CIC-IDS2017 (officiel) : https://www.unb.ca/cic/datasets/ids-2017.html\n"
        "  -> telecharger MachineLearningCSV.zip (~450 Mo compresse, 8 CSV).\n"
        "CSE-CIC-IDS2018 : https://www.unb.ca/cic/datasets/ids-2018.html\n"
        "Copier les CSV dans data/raw/ puis relancer le script sans --synthetic.\n"
        "Un miroir Kaggle existe aussi (necessite un compte) :\n"
        "  https://www.kaggle.com/datasets/cicdataset/cicids2017\n"
        "Pour un test immediat du pipeline : python scripts/run_eda.py --synthetic"
    )
