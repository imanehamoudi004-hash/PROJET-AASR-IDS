"""Normalisation des libelles bruts CIC-IDS2017 / CSE-CIC-IDS2018.

Les datasets CIC contiennent de nombreuses variantes d'ecriture :

    "BENIGN", "Benign", "DoS Hulk", "DoS attacks-Hulk",
    "Web Attack – Brute Force" (tiret cadratin), "Infilteration" (faute),
    "DDoS attacks-LOIC-HTTP", "Brute Force -Web", ...

On projette tous ces libelles vers un nombre restreint de familles
interpretables pour un SOC :

    Normal, DoS/DDoS, PortScan, Brute Force, Web Attack, Bot,
    Infiltration, Heartbleed, Other.

La normalisation est volontairement tolerante : minuscules, accents retires,
tirets/ponctuation supprimes. Le mapping est construit depuis la configuration
(``labels.family_map``) pour rester modifiable sans toucher au code.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence

import pandas as pd

OTHER = "Other"
UNKNOWN = "Unknown"


def normalize_label_key(value: object) -> str:
    """Cle de comparaison insensible a la casse, aux accents et a la ponctuation."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("–", "-").replace("—", "-").replace("_", " ")
    text = re.sub(r"[^a-zA-Z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def build_label_lookup(
    family_map: Mapping[str, Sequence[str]],
    normal_labels: Sequence[str] | None = None,
) -> dict[str, str]:
    """Construit le dictionnaire cle normalisee -> famille.

    Les doublons de cle sont detectes : un libelle ne peut appartenir qu'a une
    seule famille. En cas de collision, la premiere famille declaree gagne et
    un avertissement est emis par l'appelant via ``find_mapping_collisions``.
    """
    lookup: dict[str, str] = {}
    for family, labels in family_map.items():
        for label in labels:
            key = normalize_label_key(label)
            if key:
                lookup.setdefault(key, family)

    for label in normal_labels or ["BENIGN", "Benign", "Normal"]:
        key = normalize_label_key(label)
        if key:
            lookup[key] = "Normal"
    return lookup


def find_mapping_collisions(
    family_map: Mapping[str, Sequence[str]],
    normal_labels: Sequence[str] | None = None,
) -> dict[str, list[str]]:
    """Retourne les cles normalisees presentes dans plusieurs familles."""
    seen: dict[str, list[str]] = {}
    for family, labels in family_map.items():
        for label in labels:
            seen.setdefault(normalize_label_key(label), []).append(family)
    for label in normal_labels or ["BENIGN"]:
        seen.setdefault(normalize_label_key(label), []).append("Normal")
    return {key: fams for key, fams in seen.items() if len(set(fams)) > 1}


def to_family(
    label: object,
    family_map: Mapping[str, Sequence[str]],
    normal_labels: Sequence[str] | None = None,
    unknown_policy: str = "other",
) -> str:
    """Projette un libelle brut vers sa famille.

    ``unknown_policy`` :
      - ``"other"`` : les libelles non reconnus deviennent ``Other`` ;
      - ``"drop"``  : retourne ``Unknown`` (la ligne sera supprimee).
    """
    key = normalize_label_key(label)
    if not key:
        return UNKNOWN

    lookup = build_label_lookup(family_map, normal_labels)
    if key in lookup:
        return lookup[key]

    # Heuristiques de secours pour les variantes non listees.
    if "benign" in key or key == "normal":
        return "Normal"
    if "heartbleed" in key:
        return "Heartbleed"
    if "portscan" in key or "port scan" in key:
        return "PortScan"
    if "infiltr" in key:
        return "Infiltration"
    if key == "bot" or "botnet" in key:
        return "Bot"
    if "ddos" in key or key.startswith("dos ") or " dos " in f" {key} ":
        return "DoS/DDoS"
    if "brute" in key or "patator" in key:
        return "Brute Force"
    if "web attack" in key or "sql injection" in key or key == "xss":
        return "Web Attack"
    return OTHER if unknown_policy == "other" else UNKNOWN


def to_family_series(
    labels: pd.Series,
    family_map: Mapping[str, Sequence[str]],
    normal_labels: Sequence[str] | None = None,
    unknown_policy: str = "other",
) -> pd.Series:
    """Version vectorisee (map sur les valeurs uniques, puis reindex)."""
    unique = labels.dropna().astype(str).unique()
    mapping = {
        value: to_family(value, family_map, normal_labels, unknown_policy) for value in unique
    }
    mapped = labels.astype("string").map(mapping)
    return mapped.fillna(UNKNOWN if unknown_policy == "drop" else OTHER)


def family_sort_key(family: str) -> tuple[int, str]:
    """Ordre metier : Normal d'abord, puis attaques par ordre alphabetique."""
    return (0 if family == "Normal" else 1, family)


def sort_families(families: Sequence[str]) -> list[str]:
    return sorted(set(families), key=family_sort_key)
