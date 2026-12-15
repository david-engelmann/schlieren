"""Standalone white-box weight-diff, mechanistic circuit audit, and safety workbench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from schlieren import _native
from schlieren.hub import inspect_hf_header
from schlieren.probes import load_anchor_probes

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "blake3_hex",
    "detect_architecture",
    "diff_checkpoints",
    "generate_keypair",
    "inspect_artifact",
    "inspect_hf_header",
    "list_arch_presets",
    "load_anchor_probes",
    "merge_mechanistic_audit",
    "render_html_card",
    "sign_attestation",
    "sign_durer_witness",
    "verify_attestation",
]


def diff_checkpoints(
    base_path: str | Path,
    candidate_path: str | Path,
    *,
    top_k: int = 3,
    max_spectral_norm: float | None = None,
    max_top1_energy_ratio: float | None = None,
    min_stable_rank: float | None = None,
) -> dict[str, Any]:
    """Diff a (base, candidate_or_lora) checkpoint pair via zero-copy Rust mmap."""
    raw = _native.diff_checkpoints_json(
        str(base_path),
        str(candidate_path),
        top_k=top_k,
        max_spectral_norm=max_spectral_norm,
        max_top1_energy_ratio=max_top1_energy_ratio,
        min_stable_rank=min_stable_rank,
    )
    return json.loads(raw)


def inspect_artifact(
    path: str | Path,
    *,
    top_k: int = 3,
    max_spectral_norm: float | None = None,
    max_top1_energy_ratio: float | None = None,
    min_stable_rank: float | None = None,
) -> dict[str, Any]:
    """Inspect a standalone LoRA adapter or safetensors checkpoint on CPU."""
    raw = _native.inspect_artifact_json(
        str(path),
        top_k=top_k,
        max_spectral_norm=max_spectral_norm,
        max_top1_energy_ratio=max_top1_energy_ratio,
        min_stable_rank=min_stable_rank,
    )
    return json.loads(raw)


def render_html_card(
    report: dict[str, Any] | str,
    *,
    attestation: dict[str, Any] | str | None = None,
) -> str:
    """Render a zero-CDN interactive HTML5 Model Diff Card from a diff report."""
    rep_json = report if isinstance(report, str) else json.dumps(report)
    att_json = (
        None
        if attestation is None
        else (attestation if isinstance(attestation, str) else json.dumps(attestation))
    )
    return _native.render_html_diff_card(rep_json, attestation_json=att_json)


def generate_keypair() -> tuple[str, str]:
    """Generate a fresh Ed25519 `(signing_key_hex, verifying_key_hex)` pair."""
    return _native.generate_keypair_hex()


def sign_attestation(
    report: dict[str, Any] | str,
    signing_key_hex: str,
    *,
    witness_id: str = "schlieren_mecheval_1",
    target_model: str | None = None,
) -> dict[str, Any]:
    """Sign a standalone `schlieren-mecheval-v1` Ed25519 attestation."""
    rep_json = report if isinstance(report, str) else json.dumps(report)
    raw = _native.sign_mecheval_attestation_json(
        rep_json,
        signing_key_hex,
        witness_id=witness_id,
        target_model=target_model,
    )
    return json.loads(raw)


def verify_attestation(
    report: dict[str, Any] | str,
    attestation: dict[str, Any] | str,
    *,
    expected_pubkey_hex: str | None = None,
) -> bool:
    """Strictly verify an Ed25519 `MechEval` attestation against a report payload."""
    rep_json = report if isinstance(report, str) else json.dumps(report)
    att_json = attestation if isinstance(attestation, str) else json.dumps(attestation)
    return bool(
        _native.verify_mecheval_attestation_json(
            rep_json,
            att_json,
            expected_pubkey_hex=expected_pubkey_hex,
        )
    )


def sign_durer_witness(
    *,
    witness_id: str,
    signing_key_hex: str,
    timescale: str,
    target_model: str,
    base_weight_version: int,
    artifact_digest_hex: str,
) -> dict[str, Any]:
    """Emit an optional `DURER-COMMIT-V1` `MechEval` witness JSON fragment."""
    raw = _native.sign_durer_mecheval_witness_json(
        witness_id,
        signing_key_hex,
        timescale,
        target_model,
        base_weight_version,
        artifact_digest_hex,
    )
    return json.loads(raw)


def list_arch_presets() -> list[dict[str, Any]]:
    """Return built-in open architecture preset specifications."""
    return json.loads(_native.list_arch_presets_json())


def detect_architecture(config: dict[str, Any] | str) -> dict[str, Any]:
    """Detect architecture profile from a HuggingFace config dictionary or JSON string."""
    cfg_json = config if isinstance(config, str) else json.dumps(config)
    return json.loads(_native.detect_architecture_json(cfg_json))


def merge_mechanistic_audit(
    report: dict[str, Any] | str,
    mechanistic: dict[str, Any] | str,
) -> dict[str, Any]:
    """Attach a GPU `MechanisticAuditReport` to a `DiffReport` and re-evaluate its gate."""
    rep_json = report if isinstance(report, str) else json.dumps(report)
    mech_json = mechanistic if isinstance(mechanistic, str) else json.dumps(mechanistic)
    return json.loads(_native.merge_mechanistic_audit_json(rep_json, mech_json))


def blake3_hex(data: bytes) -> str:
    """Compute lowercase 64-char BLAKE3 digest of `data`."""
    return _native.blake3_hex(data)
