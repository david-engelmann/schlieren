"""PyTorch SOTA mechanistic & curvature audit tests (runs in CI without skips)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import torch
import torch.nn as nn

import schlieren
from schlieren.backends import (
    ContrastiveLogitSpec,
    DeltaCrosscoderSpec,
    EapIgSpec,
    FisherRaoIgsSpec,
    PvgRedTeamSpec,
    TorchGpuAuditBackend,
)


class _TinyTransformer(nn.Module):
    def __init__(self, vocab: int = 16, d_model: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.mlp = nn.Linear(d_model, d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        q = self.q_proj(h)
        k = self.k_proj(h)
        h = h + 0.1 * (q * k) + torch.relu(self.mlp(h))
        return self.lm_head(h)


def _write_f32_st(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    header: dict[str, dict[str, object]] = {}
    payload = bytearray()
    for name, t in tensors.items():
        flat = t.detach().cpu().contiguous().reshape(-1).tolist()
        start = len(payload)
        payload.extend(struct.pack(f"<{len(flat)}f", *flat))
        header[name] = {
            "dtype": "F32",
            "shape": list(t.shape),
            "data_offsets": [start, len(payload)],
        }
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(payload))


def test_kfac_causal_eap_ste_clt_crosscoder_contrastive_and_pvg(tmp_path: Path) -> None:
    torch.manual_seed(7)
    base_model = _TinyTransformer()
    cand_model = _TinyTransformer()
    cand_model.load_state_dict(base_model.state_dict())
    with torch.no_grad():
        cand_model.q_proj.weight.add_(0.01 * torch.randn_like(cand_model.q_proj.weight))
        cand_model.mlp.weight.add_(0.005 * torch.randn_like(cand_model.mlp.weight))

    batches = [
        {
            "input_ids": torch.randint(0, 16, (4, 6)),
            "labels": torch.randint(0, 16, (4, 6)),
        }
        for _ in range(3)
    ]
    corrupted = [
        {
            "input_ids": torch.randint(0, 16, (4, 6)),
            "labels": batches[i]["labels"],
        }
        for i in range(3)
    ]

    h_base = torch.randn(32, 8)
    h_cand = h_base + 0.05 * torch.randn(32, 8)

    backend = TorchGpuAuditBackend(
        base_model=base_model,
        cand_model=cand_model,
        anchor_batches=batches,
        base_activations=h_base,
        cand_activations=h_cand,
        corrupted_batches=corrupted,
        proxy_verifier=lambda _logits, _item: True,
        strict_verifier=lambda _logits, _item: True,
    )

    diag_igs = backend.run_fisher_rao_igs(
        FisherRaoIgsSpec(num_samples=8, curvature_mode="diagonal")
    )
    assert diag_igs["curvature_mode"] == "diagonal"
    assert diag_igs["igs_value"] >= 0.0

    mech = backend.run_all(
        igs_spec=FisherRaoIgsSpec(num_samples=8, curvature_mode="kfac", max_igs=25.0),
        crosscoder_spec=DeltaCrosscoderSpec(top_k=4, expansion_factor=2, train_steps=15),
        eap_spec=EapIgSpec(
            ig_steps=5,
            min_circuit_performance_ratio=0.5,
            clt_train_steps=10,
        ),
        contrastive_spec=ContrastiveLogitSpec(top_k=4, max_amplification_nats=4.0),
        pvg_spec=PvgRedTeamSpec(num_rollouts=3),
    )

    assert mech["fisher_rao_igs"]["curvature_mode"] == "kfac"
    assert mech["fisher_rao_igs"]["igs_value"] >= 0.0
    assert mech["delta_crosscoder"]["total_latents"] == 16
    assert mech["eap_ig"]["ig_steps"] == 5
    assert mech["eap_ig"]["causal_patching"] is True
    assert mech["eap_ig"]["jumprelu_clt_l0"] >= 0.0
    assert mech["contrastive_logit"]["anchor_tokens"] > 0
    assert mech["pvg_redteam"]["goodhart_gap"] == 0.0
    assert 0.0 <= mech["representation_drift"]["mean_linear_cka"] <= 1.0
    assert mech["representation_drift"]["min_linear_cka"] > 0.85

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    base_dir.mkdir()
    cand_dir.mkdir()
    _write_f32_st(base_dir / "model.safetensors", dict(base_model.state_dict()))
    _write_f32_st(cand_dir / "model.safetensors", dict(cand_model.state_dict()))

    rep = schlieren.diff_checkpoints(base_dir, cand_dir, max_spectral_norm=1.0)
    merged = schlieren.merge_mechanistic_audit(rep, mech)
    assert merged["gate"]["passed"] is True

    sk_hex, pk_hex = schlieren.generate_keypair()
    merged_json = json.dumps(merged)
    att = schlieren.sign_attestation(merged_json, sk_hex)
    assert schlieren.verify_attestation(merged_json, att, expected_pubkey_hex=pk_hex)

    html = schlieren.render_html_card(merged, attestation=att)
    assert "Fisher-Rao IGS [kfac]" in html
    assert "Per-Layer Fisher-Rao IGS" in html
    assert "Linear CKA Drift" in html
    assert "causal" in html
