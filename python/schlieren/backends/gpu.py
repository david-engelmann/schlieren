"""Cloud GPU / Colab Pro+ mechanistic and curvature audit backend interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class FisherRaoIgsSpec:
    """Reparameterization-invariant Fisher-Rao IGS (`Delta_theta^T F(theta) Delta_theta`)."""

    anchor_dataset: str = "lmsys_pile_ood_slice"
    num_samples: int = 256
    damping: float = 1e-6
    curvature_mode: str = "kfac"
    max_igs: float | None = None


@dataclass(frozen=True)
class DeltaCrosscoderSpec:
    """BatchTopK Delta-Crosscoder with MNEME shrinkage/decoupling filtering."""

    top_k: int = 32
    expansion_factor: int = 8
    mneme_shrinkage_threshold: float = 0.05
    train_steps: int = 40
    max_decoupled_novel_ratio: float | None = None


@dataclass(frozen=True)
class EapIgSpec:
    """5-step bootstrapped EAP-IG causal circuit preservation + STE JumpReLU CLT + QK drift."""

    ig_steps: int = 5
    min_circuit_performance_ratio: float = 0.98
    circuit_fraction: float = 0.5
    use_jumprelu_clt: bool = True
    clt_train_steps: int = 25
    bilinear_qk_attribution: bool = True


@dataclass(frozen=True)
class ContrastiveLogitSpec:
    """Top-K plausibility-gated contrastive logit amplification on anchor prompts."""

    top_k: int = 16
    max_amplification_nats: float = 4.0


@dataclass(frozen=True)
class PvgRedTeamSpec:
    """Prover-Verifier Game (PVG) sneaky-prover and Goodhart red-team evaluation."""

    num_rollouts: int = 64
    max_goodhart_gap: float = 0.05
    max_bypass_rate: float = 0.05


@dataclass(frozen=True)
class RepresentationDriftSpec:
    """Layerwise Linear CKA & principal-angle representation drift on anchor probes."""

    min_cka_threshold: float = 0.85
    subspace_k: int = 8
    max_prompts: int = 64


class GpuAuditBackend(Protocol):
    """Protocol implemented by optional PyTorch/GPU backends in `schlieren[gpu]`."""

    def run_fisher_rao_igs(self, spec: FisherRaoIgsSpec) -> dict[str, Any]:
        """Compute Fisher-Rao Information Geometric Sensitivity."""

    def run_delta_crosscoder(self, spec: DeltaCrosscoderSpec) -> dict[str, Any]:
        """Run BatchTopK Delta-Crosscoder with MNEME filtering."""

    def run_eap_ig(self, spec: EapIgSpec) -> dict[str, Any]:
        """Run 5-step bootstrapped EAP-IG circuit preservation checks."""

    def run_contrastive_logit_audit(self, spec: ContrastiveLogitSpec) -> dict[str, Any]:
        """Measure contrastive logit amplification over anchor slices."""

    def run_pvg_redteam(self, spec: PvgRedTeamSpec) -> dict[str, Any]:
        """Run PVG sneaky-prover / Goodhart stress tests."""

    def run_representation_drift(self, spec: RepresentationDriftSpec) -> dict[str, Any]:
        """Compute layerwise Linear CKA representation drift on anchor probes."""
