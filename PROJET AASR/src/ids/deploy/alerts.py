"""Alertes SIEM : format CEF (ArcSight) et Syslog RFC 5424 (etape 7).

Objectif : transformer une prediction en evenement exploitable par un SIEM,
sans dependre d'un produit commercial. Deux formats sont produits :

- **CEF** (Common Event Format), texte ``CEF:0|...`` lisible par ArcSight,
  QRadar, Splunk (via parseur) et la plupart des SIEM ;
- **Syslog RFC 5424**, enveloppe de transport (UDP ou TCP) qui peut contenir
  le message CEF.

La severite combine la probabilite d'attaque et la criticite de la famille.
Elle sert a **prioriser la qualification**, jamais a declencher un blocage
automatique : le mode IPS reste une decision humaine et progressive.

Les champs de contexte (IP source/destination, ports, horodatage) proviennent
des colonnes brutes conservees a cote des predictions. Ils ne participent pas
au modele mais sont indispensables a l'enquete.
"""

from __future__ import annotations

import logging
import socket
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

LOGGER = logging.getLogger(__name__)

CEF_PREFIX = "CEF:0"

# Criticite relative des familles : un Bot ou une Infiltration peuvent signaler
# une persistence ou un mouvement lateral, un PortScan est souvent un prelude.
FAMILY_CRITICALITY: dict[str, float] = {
    "Infiltration": 1.0,
    "Bot": 1.0,
    "Heartbleed": 0.95,
    "DoS/DDoS": 0.9,
    "Brute Force": 0.85,
    "Web Attack": 0.8,
    "PortScan": 0.7,
    "Normal": 0.0,
}

# Severite Syslog RFC 5424 (0 = emergency ... 7 = debug).
_SYSLOG_SEVERITY_BY_CEF = (
    (10, 2),  # critical
    (8, 3),  # error
    (6, 4),  # warning
    (4, 5),  # notice
    (1, 6),  # informational
)


def severity_for(probability: float, family: str) -> int:
    """Severite CEF 1-10 a partir de la probabilite et de la famille."""
    weight = FAMILY_CRITICALITY.get(family, 0.75)
    score = 10.0 * max(0.0, min(1.0, probability)) * weight
    return int(max(1, min(10, round(score))))


def syslog_severity(cef_severity: int) -> int:
    """Convertit une severite CEF (1-10) en severite Syslog (0-7)."""
    for threshold, value in _SYSLOG_SEVERITY_BY_CEF:
        if cef_severity >= threshold:
            return value
    return 6


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _context_value(row: Mapping[str, Any], key: str) -> str | None:
    value = row.get(key)
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):  # valeur non scalaire : on la formate telle quelle
        pass
    text = str(value).strip()
    return text or None


def predictions_to_alerts(
    predictions: pd.DataFrame,
    *,
    model_name: str,
    threshold: float,
    dataset_origin: str = "unknown",
    hostname: str | None = None,
    sensor: str = "aasr-sensor",
    max_alerts: int | None = None,
) -> list[dict[str, Any]]:
    """Convertit les lignes ``is_alert`` en evenements prets pour le SIEM."""
    if predictions is None or len(predictions) == 0:
        return []
    alerts_frame = predictions[predictions["is_alert"].astype(bool)]
    if max_alerts is not None and max_alerts >= 0:
        alerts_frame = alerts_frame.head(max_alerts)

    alerts: list[dict[str, Any]] = []
    for row in alerts_frame.to_dict(orient="records"):
        family = str(row.get("alert_family") or row.get("predicted_family") or "Unknown")
        probability = float(row.get("attack_probability", 0.0))
        cef_severity = severity_for(probability, family)
        alerts.append(
            {
                "timestamp": str(row.get("Timestamp") or _now()),
                "detected_at": _now(),
                "hostname": hostname or socket.gethostname() or sensor,
                "sensor": sensor,
                "family": family,
                "predicted_family": str(row.get("predicted_family", family)),
                "confidence": float(row.get("confidence", probability)),
                "attack_probability": probability,
                "severity": cef_severity,
                "syslog_severity": syslog_severity(cef_severity),
                "threshold": float(threshold),
                "model_name": model_name,
                "dataset_origin": dataset_origin,
                "src": _context_value(row, "Source IP"),
                "dst": _context_value(row, "Destination IP"),
                "spt": _context_value(row, "Source Port"),
                "dpt": _context_value(row, "Destination Port"),
            }
        )
    return alerts


def _cef_header(value: Any) -> str:
    """Echappe un champ d'en-tete CEF (``|`` et ``\\``)."""
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _cef_extension(value: Any) -> str:
    """Echappe une valeur d'extension CEF (``=``, ``\\``, retours ligne)."""
    text = str(value).replace("\\", "\\\\").replace("=", "\\=")
    return text.replace("\n", "\\n").replace("\r", "")


def format_cef(
    alert: Mapping[str, Any],
    *,
    vendor: str = "AASR",
    product: str = "AASR-IDS",
    version: str = "0.1.0",
    device_event_class_id: int | str = 100,
) -> str:
    """Formate une alerte au standard CEF 0."""
    header = "|".join(
        [
            CEF_PREFIX,
            _cef_header(vendor),
            _cef_header(product),
            _cef_header(version),
            _cef_header(device_event_class_id),
            _cef_header(alert.get("family", "Unknown")),
            str(int(alert.get("severity", 5))),
        ]
    )
    message = (
        f"{alert.get('family', 'Unknown')} detecte "
        f"(probabilite {float(alert.get('attack_probability', 0.0)):.3f}, "
        f"modele {alert.get('model_name', 'unknown')})"
    )
    fields = [
        ("rt", alert.get("detected_at") or alert.get("timestamp")),
        ("src", alert.get("src")),
        ("dst", alert.get("dst")),
        ("spt", alert.get("spt")),
        ("dpt", alert.get("dpt")),
        ("cs1Label", "PredictedFamily"),
        ("cs1", alert.get("predicted_family")),
        ("cs2Label", "Confidence"),
        ("cs2", f"{float(alert.get('confidence', 0.0)):.4f}"),
        ("cs3Label", "AttackProbability"),
        ("cs3", f"{float(alert.get('attack_probability', 0.0)):.4f}"),
        ("cs4Label", "Model"),
        ("cs4", alert.get("model_name")),
        ("cs5Label", "Threshold"),
        ("cs5", f"{float(alert.get('threshold', 0.5)):.4f}"),
        ("cs6Label", "DatasetOrigin"),
        ("cs6", alert.get("dataset_origin")),
        ("sensor", alert.get("sensor")),
        ("msg", message),
    ]
    extension = " ".join(
        f"{key}={_cef_extension(value)}"
        for key, value in fields
        if value is not None and not (isinstance(value, float) and pd.isna(value))
    )
    return f"{header}|{extension}"


def format_syslog(
    message: str,
    *,
    hostname: str,
    app_name: str = "aasr-ids",
    facility: int = 1,
    severity: int = 5,
    procid: str = "-",
    msgid: str = "IDS",
) -> str:
    """Enveloppe un message CEF dans un paquet Syslog RFC 5424."""
    facility = int(facility) if 0 <= int(facility) <= 23 else 1
    severity = int(severity) if 0 <= int(severity) <= 7 else 6
    priority = facility * 8 + severity
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    host = hostname or "-"
    return (
        f"<{priority}>1 {timestamp} {host} {app_name} {procid} {msgid} - {message}"
    )


def write_cef(alerts: Iterable[Mapping[str, Any]], path: str | Path, **format_kwargs: Any) -> Path:
    """Ecrit un fichier CEF (une ligne par alerte)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for alert in alerts:
            handle.write(format_cef(alert, **format_kwargs) + "\n")
            count += 1
    LOGGER.info("%d alerte(s) CEF ecrite(s) dans %s", count, path)
    return path


class SyslogSender:
    """Emetteur Syslog UDP/TCP minimaliste (RFC 5424)."""

    def __init__(
        self,
        host: str,
        port: int = 514,
        *,
        protocol: str = "udp",
        timeout: float = 3.0,
    ) -> None:
        if protocol not in {"udp", "tcp"}:
            raise ValueError(f"Protocole Syslog inconnu : {protocol!r}")
        self.host = host
        self.port = int(port)
        self.protocol = protocol
        self.timeout = float(timeout)
        self._socket: socket.socket | None = None

    def _connect(self) -> socket.socket:
        if self._socket is None:
            kind = socket.SOCK_DGRAM if self.protocol == "udp" else socket.SOCK_STREAM
            sock = socket.socket(socket.AF_INET, kind)
            sock.settimeout(self.timeout)
            if self.protocol == "tcp":
                sock.connect((self.host, self.port))
            self._socket = sock
        return self._socket

    def send(self, message: str) -> None:
        payload = message.encode("utf-8")
        if self.protocol == "udp":
            self._connect().sendto(payload, (self.host, self.port))
        else:
            self._connect().sendall(payload + b"\n")

    def send_many(self, messages: Iterable[str]) -> int:
        count = 0
        for message in messages:
            self.send(message)
            count += 1
        return count

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None

    def __enter__(self) -> SyslogSender:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def send_alerts(
    alerts: Iterable[Mapping[str, Any]],
    *,
    host: str,
    port: int = 514,
    protocol: str = "udp",
    hostname: str,
    app_name: str = "aasr-ids",
    facility: int = 1,
    timeout: float = 3.0,
    **cef_kwargs: Any,
) -> int:
    """Formate puis envoie les alertes en Syslog/CEF. Retourne le nombre envoye."""
    messages = []
    for alert in alerts:
        cef = format_cef(alert, **cef_kwargs)
        messages.append(
            format_syslog(
                cef,
                hostname=hostname or socket.gethostname(),
                app_name=app_name,
                facility=facility,
                severity=int(alert.get("syslog_severity", 6)),
            )
        )
    with SyslogSender(host, port, protocol=protocol, timeout=timeout) as sender:
        return sender.send_many(messages)
