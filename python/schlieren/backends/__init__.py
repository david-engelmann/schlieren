"""Typed interfaces and PyTorch/GPU backends for mechanistic and curvature audits."""

from schlieren.backends.gpu import (
    ContrastiveLogitSpec,
    DeltaCrosscoderSpec,
    EapIgSpec,
    FisherRaoIgsSpec,
    GpuAuditBackend,
    PvgRedTeamSpec,
    RepresentationDriftSpec,
)
from schlieren.backends.torch_audits import (
    TorchGpuAuditBackend,
    run_contrastive_logit_audit,
    run_delta_crosscoder,
    run_eap_ig,
    run_fisher_rao_igs,
    run_pvg_redteam,
    run_representation_drift,
)

__all__ = [
    "ContrastiveLogitSpec",
    "DeltaCrosscoderSpec",
    "EapIgSpec",
    "FisherRaoIgsSpec",
    "GpuAuditBackend",
    "PvgRedTeamSpec",
    "RepresentationDriftSpec",
    "TorchGpuAuditBackend",
    "run_contrastive_logit_audit",
    "run_delta_crosscoder",
    "run_eap_ig",
    "run_fisher_rao_igs",
    "run_pvg_redteam",
    "run_representation_drift",
]
