"""Deploiement : inference sur flux et emission d'alertes SIEM (etape 7)."""

from ids.deploy.alerts import (
    SyslogSender,
    format_cef,
    format_syslog,
    predictions_to_alerts,
    send_alerts,
    severity_for,
    write_cef,
)
from ids.deploy.inference import (
    DeploymentError,
    FlowScorer,
    SchemaError,
    ScoringMetadata,
    ScoringResult,
)

__all__ = [
    "DeploymentError",
    "FlowScorer",
    "SchemaError",
    "ScoringMetadata",
    "ScoringResult",
    "SyslogSender",
    "format_cef",
    "format_syslog",
    "predictions_to_alerts",
    "send_alerts",
    "severity_for",
    "write_cef",
]
