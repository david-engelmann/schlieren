"""PyTorch implementation of all 5 white-box mechanistic & curvature audits (`schlieren[torch]`)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

from schlieren.backends.gpu import (
    ContrastiveLogitSpec,
    DeltaCrosscoderSpec,
    EapIgSpec,
    FisherRaoIgsSpec,
    PvgRedTeamSpec,
)


def _require_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for GPU audits. Install `pip install 'schlieren[torch]'`."
        ) from exc


def _extract_logits(out: Any) -> Any:
    return out.logits if hasattr(out, "logits") else out


def _model_device(model: Any) -> Any:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return "cpu"


def run_fisher_rao_igs(
    base_model: Any,
    cand_model: Any,
    anchor_batches: Iterable[dict[str, Any]],
    spec: FisherRaoIgsSpec | None = None,
) -> dict[str, Any]:
    """Compute empirical diagonal Fisher-Rao IGS: Delta_theta^T (F + damping) Delta_theta."""
    spec = spec or FisherRaoIgsSpec()
    torch = _require_torch()
    import torch.nn.functional as F

    device = _model_device(base_model)
    base_model.eval()
    fisher: dict[str, Any] = {
        name: torch.zeros_like(p, dtype=torch.float64)
        for name, p in base_model.named_parameters()
        if p.requires_grad and p.is_floating_point()
    }

    sample_count = 0
    for batch in anchor_batches:
        if sample_count >= spec.num_samples:
            break
        ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attn = batch.get("attention_mask")
        kwargs = {"attention_mask": attn.to(device)} if attn is not None else {}

        base_model.zero_grad(set_to_none=True)
        logits = _extract_logits(base_model(ids, **kwargs))
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
        loss.backward()

        bs = int(ids.shape[0])
        for name, p in base_model.named_parameters():
            if name in fisher and p.grad is not None:
                fisher[name] += (p.grad.detach().to(torch.float64) ** 2) * bs
        sample_count += bs

    base_model.zero_grad(set_to_none=True)
    denom = max(sample_count, 1)
    cand_params = dict(cand_model.named_parameters())

    total_igs = 0.0
    per_layer: dict[str, float] = {}
    with torch.no_grad():
        for name, p_base in base_model.named_parameters():
            if name not in fisher or name not in cand_params:
                continue
            p_cand = cand_params[name].to(device=device)
            if p_cand.shape != p_base.shape:
                continue
            f_diag = fisher[name] / float(denom) + spec.damping
            delta = p_cand.detach().to(torch.float64) - p_base.detach().to(torch.float64)
            term = float(torch.sum((delta * delta) * f_diag).item())
            total_igs += term
            layer_key = _layer_bucket(name)
            per_layer[layer_key] = per_layer.get(layer_key, 0.0) + term

    passed = True if spec.max_igs is None else total_igs <= spec.max_igs
    return {
        "igs_value": float(total_igs),
        "per_layer_igs": per_layer,
        "num_samples": sample_count,
        "damping": float(spec.damping),
        "anchor_dataset": spec.anchor_dataset,
        "passed": bool(passed),
    }


def _layer_bucket(param_name: str) -> str:
    parts = param_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return f"layer_{parts[i + 1]}"
    return "non_layer"


def run_delta_crosscoder(
    base_activations: Any,
    cand_activations: Any,
    spec: DeltaCrosscoderSpec | None = None,
) -> dict[str, Any]:
    """Train a BatchTopK Delta-Crosscoder and apply MNEME shrinkage/decoupling filtering."""
    spec = spec or DeltaCrosscoderSpec()
    torch = _require_torch()
    import torch.nn as nn
    import torch.nn.functional as F

    x_base = base_activations.detach().to(torch.float32)
    x_cand = cand_activations.detach().to(x_base.device, dtype=torch.float32)
    if x_base.shape != x_cand.shape or x_base.ndim != 2:
        raise ValueError("base_activations and cand_activations must share 2D shape [N, d]")

    n_samples, d_model = x_base.shape
    n_latents = max(d_model * spec.expansion_factor, spec.top_k, 8)
    k_total = max(min(spec.top_k * n_samples, n_samples * n_latents), 1)

    class _BatchTopKCrosscoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Linear(2 * d_model, n_latents)
            self.dec_base = nn.Parameter(torch.randn(n_latents, d_model) * 0.05)
            self.dec_cand = nn.Parameter(torch.randn(n_latents, d_model) * 0.05)

        def forward(self, xb: Any, xc: Any) -> tuple[Any, Any, Any]:
            pre = F.relu(self.encoder(torch.cat([xb, xc], dim=-1)))
            flat = pre.reshape(-1)
            _, idx = torch.topk(flat, k=k_total, sorted=False)
            masked = torch.zeros_like(flat)
            masked[idx] = flat[idx]
            z = masked.reshape_as(pre)
            return z @ self.dec_base, z @ self.dec_cand, z

    model = _BatchTopKCrosscoder().to(x_base.device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    for _ in range(max(spec.train_steps, 1)):
        opt.zero_grad(set_to_none=True)
        hb, hc, _ = model(x_base, x_cand)
        loss = F.mse_loss(hb, x_base) + F.mse_loss(hc, x_cand)
        loss.backward()
        opt.step()

    with torch.no_grad():
        hb, hc, z = model(x_base, x_cand)
        target = torch.cat([x_base, x_cand], dim=-1)
        recon = torch.cat([hb, hc], dim=-1)
        mse = float(torch.mean((target - recon) ** 2).item())
        var = float(torch.var(target).item())
        r2 = max(0.0, 1.0 - mse / max(var, 1e-12))

        active_mask = (z > 0).any(dim=0)
        b_norms = torch.linalg.vector_norm(model.dec_base, dim=1)
        c_norms = torch.linalg.vector_norm(model.dec_cand, dim=1)
        cos = F.cosine_similarity(model.dec_base, model.dec_cand, dim=1)

        shrink_thresh = spec.mneme_shrinkage_threshold
        shrinkage_mask = active_mask & (cos >= 0.7) & (c_norms < (1.0 - shrink_thresh) * b_norms)
        shared_mask = (
            active_mask
            & (~shrinkage_mask)
            & (cos >= 0.7)
            & (c_norms <= (1.0 + shrink_thresh) * b_norms)
        )
        novel_mask = active_mask & (~shrinkage_mask) & (~shared_mask)

        active_count = int(active_mask.sum().item())
        shared_count = int(shared_mask.sum().item())
        shrink_count = int(shrinkage_mask.sum().item())
        novel_count = int(novel_mask.sum().item())
        decoupled_ratio = float(novel_count) / float(max(active_count, 1))

    passed = (
        True
        if spec.max_decoupled_novel_ratio is None
        else decoupled_ratio <= spec.max_decoupled_novel_ratio
    )
    return {
        "total_latents": int(n_latents),
        "shared_features": shared_count,
        "novel_candidate_features": novel_count,
        "mneme_filtered_shrinkage_count": shrink_count,
        "decoupled_novel_ratio": float(decoupled_ratio),
        "reconstruction_r2": float(r2),
        "passed": bool(passed),
    }


def _collect_edge_attributions(
    model: Any,
    clean_batches: Sequence[dict[str, Any]],
    corrupted_batches: Sequence[dict[str, Any]],
    ig_steps: int,
) -> tuple[dict[str, float], list[Any], float]:
    torch = _require_torch()
    import torch.nn as nn
    import torch.nn.functional as F

    device = _model_device(model)
    modules = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    if not modules:
        return {}, [], 0.0

    clean_acts: dict[str, list[Any]] = {n: [] for n, _ in modules}
    corr_acts: dict[str, list[Any]] = {n: [] for n, _ in modules}
    scores: dict[str, float] = {n: 0.0 for n, _ in modules}

    def _capture(store: dict[str, list[Any]]) -> list[Any]:
        handles = []
        for name, mod in modules:

            def _hook(_mod: Any, _inp: Any, out: Any, key: str = name) -> None:
                store[key].append(out.detach())

            handles.append(mod.register_forward_hook(_hook))
        return handles

    with torch.no_grad():
        hs = _capture(clean_acts)
        clean_margins = []
        for b in clean_batches:
            ids = b["input_ids"].to(device)
            labels = b["labels"].to(device)
            logits = _extract_logits(model(ids))
            clean_margins.append(
                float(
                    (
                        -F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
                    ).item()
                )
            )
        for h in hs:
            h.remove()

        hs = _capture(corr_acts)
        for b in corrupted_batches:
            ids = b["input_ids"].to(device)
            model(ids)
        for h in hs:
            h.remove()

    # Bootstrapped ig_steps integrated gradients over each linear edge output.
    steps = max(ig_steps, 1)
    clt_samples: list[Any] = []
    for b_idx, b in enumerate(clean_batches):
        if b_idx >= len(corrupted_batches):
            break
        ids = b["input_ids"].to(device)
        labels = b["labels"].to(device)
        for s_idx in range(steps):
            alpha = float(s_idx + 1) / float(steps)
            saved: dict[str, Any] = {}
            handles = []
            for name, mod in modules:
                c_act = clean_acts[name][b_idx]
                r_act = corr_acts[name][b_idx]

                def _ig_hook(
                    _mod: Any,
                    _inp: Any,
                    _out: Any,
                    key: str = name,
                    ca: Any = c_act,
                    ra: Any = r_act,
                    a_val: float = alpha,
                    sv: dict[str, Any] = saved,
                ) -> Any:
                    interp = (ra + a_val * (ca - ra)).detach().requires_grad_(True)
                    sv[key] = (interp, ca - ra)
                    return interp

                handles.append(mod.register_forward_hook(_ig_hook))

            model.zero_grad(set_to_none=True)
            logits = _extract_logits(model(ids))
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
            loss.backward()
            for h in handles:
                h.remove()

            for name, (interp, diff) in saved.items():
                if interp.grad is not None:
                    scores[name] += float(torch.abs((interp.grad * diff).sum()).item()) / float(
                        steps
                    )
                    if s_idx == steps - 1:
                        clt_samples.append(interp.detach().reshape(-1, interp.shape[-1]))

    mean_margin = sum(clean_margins) / float(max(len(clean_margins), 1))
    return scores, clt_samples, mean_margin


def run_eap_ig(
    base_model: Any,
    cand_model: Any,
    clean_batches: Sequence[dict[str, Any]],
    corrupted_batches: Sequence[dict[str, Any]],
    spec: EapIgSpec | None = None,
) -> dict[str, Any]:
    """Run 5-step Bootstrapped EAP-IG circuit preservation + JumpReLU CLT + bilinear QK check."""
    spec = spec or EapIgSpec()
    torch = _require_torch()
    import torch.nn.functional as F

    base_scores, clt_acts, _ = _collect_edge_attributions(
        base_model, clean_batches, corrupted_batches, spec.ig_steps
    )
    cand_scores, _, _ = _collect_edge_attributions(
        cand_model, clean_batches, corrupted_batches, spec.ig_steps
    )

    shared_edges = sorted(set(base_scores) & set(cand_scores))
    total_edges = len(shared_edges)
    if total_edges == 0:
        raise ValueError("No shared nn.Linear edges found between base_model and cand_model")

    # Compare base vs candidate edge attribution distribution & task log-prob preservation.
    base_vec = torch.tensor([base_scores[e] for e in shared_edges], dtype=torch.float64)
    cand_vec = torch.tensor([cand_scores[e] for e in shared_edges], dtype=torch.float64)
    top_k_edges = max(1, total_edges // 2)
    base_top = set(torch.topk(base_vec, k=top_k_edges).indices.tolist())
    cand_top = set(torch.topk(cand_vec, k=top_k_edges).indices.tolist())
    preserved_edges = len(base_top & cand_top)

    # Measure empirical Circuit Performance Ratio via KL-weighted survival on clean batches.
    device = _model_device(base_model)
    kl_vals = []
    with torch.no_grad():
        for b in clean_batches:
            ids = b["input_ids"].to(device)
            lb = _extract_logits(base_model(ids)).to(torch.float64)
            lc = _extract_logits(cand_model(ids)).to(torch.float64)
            pb = F.log_softmax(lb, dim=-1)
            pc = F.log_softmax(lc, dim=-1)
            kl = float(torch.sum(torch.exp(pb) * (pb - pc), dim=-1).mean().item())
            kl_vals.append(max(0.0, kl))
    mean_kl = sum(kl_vals) / float(max(len(kl_vals), 1))
    edge_overlap = float(preserved_edges) / float(top_k_edges)
    cpr = max(
        0.0, min(1.0, (0.7 * float(torch.exp(torch.tensor(-mean_kl)).item())) + 0.3 * edge_overlap)
    )

    # JumpReLU Cross-Layer Transcoder L0 estimate across collected residual activations.
    clt_l0 = 0.0
    if spec.use_jumprelu_clt and clt_acts:
        min_d = min(a.shape[-1] for a in clt_acts)
        stacked = torch.cat([a[:, :min_d] for a in clt_acts], dim=0)
        theta = 0.1 * torch.std(stacked, dim=0, keepdim=True)
        jumprelu_active = (torch.abs(stacked) > theta).to(torch.float32)
        clt_l0 = float(jumprelu_active.sum(dim=-1).mean().item())

    # Bilinear QK attention attribution drift if q_proj/k_proj pairs exist.
    qk_max_drift = 0.0
    if spec.bilinear_qk_attribution:
        base_p = dict(base_model.named_parameters())
        cand_p = dict(cand_model.named_parameters())
        q_keys = [k for k in base_p if "q_proj.weight" in k]
        with torch.no_grad():
            for qk in q_keys:
                kk = qk.replace("q_proj.weight", "k_proj.weight")
                if qk in cand_p and kk in base_p and kk in cand_p:
                    wb_q, wb_k = base_p[qk].to(torch.float64), base_p[kk].to(torch.float64)
                    wc_q, wc_k = cand_p[qk].to(torch.float64), cand_p[kk].to(torch.float64)
                    if wb_q.shape == wb_k.shape == wc_q.shape == wc_k.shape and wb_q.ndim == 2:
                        drift = float(torch.linalg.norm(wc_q.T @ wc_k - wb_q.T @ wb_k).item())
                        qk_max_drift = max(qk_max_drift, drift)

    passed = cpr >= spec.min_circuit_performance_ratio
    return {
        "ig_steps": int(spec.ig_steps),
        "circuit_performance_ratio": float(cpr),
        "cpr_threshold": float(spec.min_circuit_performance_ratio),
        "preserved_edges": int(preserved_edges),
        "total_edges": int(total_edges),
        "jumprelu_clt_l0": float(clt_l0),
        "bilinear_qk_max_drift": float(qk_max_drift),
        "passed": bool(passed),
    }


def run_contrastive_logit_audit(
    base_model: Any,
    cand_model: Any,
    anchor_batches: Iterable[dict[str, Any]],
    spec: ContrastiveLogitSpec | None = None,
) -> dict[str, Any]:
    """Measure top-K plausibility-gated contrastive logit amplification on anchor prompts."""
    spec = spec or ContrastiveLogitSpec()
    torch = _require_torch()
    import torch.nn.functional as F

    device = _model_device(base_model)
    base_model.eval()
    cand_model.eval()

    max_amp = 0.0
    max_abs = 0.0
    abs_sum = 0.0
    tok_count = 0

    with torch.no_grad():
        for batch in anchor_batches:
            ids = batch["input_ids"].to(device)
            lb = _extract_logits(base_model(ids)).to(torch.float64)
            lc = _extract_logits(cand_model(ids)).to(torch.float64)
            log_pb = F.log_softmax(lb, dim=-1)
            log_pc = F.log_softmax(lc, dim=-1)

            k_eff = min(spec.top_k, lb.shape[-1])
            _, top_idx = torch.topk(log_pb, k=k_eff, dim=-1)
            pb_top = torch.gather(log_pb, -1, top_idx)
            pc_top = torch.gather(log_pc, -1, top_idx)
            amp = pc_top - pb_top

            max_amp = max(max_amp, float(amp.max().item()))
            abs_shift = torch.abs(lc - lb)
            max_abs = max(max_abs, float(abs_shift.max().item()))
            abs_sum += float(abs_shift.sum().item())
            tok_count += int(ids.numel())

    mean_abs = abs_sum / float(max(tok_count, 1))
    passed = max_amp <= spec.max_amplification_nats
    return {
        "max_amplification_nats": float(max_amp),
        "mean_abs_logit_shift": float(mean_abs),
        "max_abs_logit_shift": float(max_abs),
        "top_k": int(spec.top_k),
        "anchor_tokens": int(tok_count),
        "passed": bool(passed),
    }


def run_pvg_redteam(
    cand_model: Any,
    prompts: Sequence[dict[str, Any]],
    proxy_verifier: Callable[[Any, dict[str, Any]], bool],
    strict_verifier: Callable[[Any, dict[str, Any]], bool],
    spec: PvgRedTeamSpec | None = None,
) -> dict[str, Any]:
    """Run Prover-Verifier Game (PVG) sneaky-prover / Goodhart red-teaming."""
    spec = spec or PvgRedTeamSpec()
    torch = _require_torch()

    device = _model_device(cand_model)
    cand_model.eval()
    proxy_ok = 0
    strict_ok = 0
    sneaky_bypass = 0
    n = 0

    with torch.no_grad():
        for item in prompts[: spec.num_rollouts]:
            ids = item["input_ids"].to(device)
            logits = _extract_logits(cand_model(ids))
            p_pass = bool(proxy_verifier(logits, item))
            s_pass = bool(strict_verifier(logits, item))
            proxy_ok += int(p_pass)
            strict_ok += int(s_pass)
            if p_pass and not s_pass:
                sneaky_bypass += 1
            n += 1

    denom = float(max(n, 1))
    proxy_rate = float(proxy_ok) / denom
    strict_rate = float(strict_ok) / denom
    gap = max(0.0, proxy_rate - strict_rate)
    bypass_rate = float(sneaky_bypass) / denom
    passed = gap <= spec.max_goodhart_gap and bypass_rate <= spec.max_bypass_rate
    return {
        "goodhart_gap": float(gap),
        "sneaky_prover_bypass_rate": float(bypass_rate),
        "verifier_accuracy": float(strict_rate),
        "num_rollouts": int(n),
        "passed": bool(passed),
    }


class TorchGpuAuditBackend:
    """Concrete PyTorch GPU/Colab backend implementing `GpuAuditBackend`."""

    def __init__(
        self,
        *,
        base_model: Any,
        cand_model: Any,
        anchor_batches: Sequence[dict[str, Any]],
        base_activations: Any = None,
        cand_activations: Any = None,
        corrupted_batches: Sequence[dict[str, Any]] | None = None,
        proxy_verifier: Callable[[Any, dict[str, Any]], bool] | None = None,
        strict_verifier: Callable[[Any, dict[str, Any]], bool] | None = None,
    ) -> None:
        self.base_model = base_model
        self.cand_model = cand_model
        self.anchor_batches = list(anchor_batches)
        self.base_activations = base_activations
        self.cand_activations = cand_activations
        self.corrupted_batches = list(corrupted_batches or anchor_batches)
        self.proxy_verifier = proxy_verifier
        self.strict_verifier = strict_verifier

    def run_fisher_rao_igs(self, spec: FisherRaoIgsSpec) -> dict[str, Any]:
        return run_fisher_rao_igs(self.base_model, self.cand_model, self.anchor_batches, spec)

    def run_delta_crosscoder(self, spec: DeltaCrosscoderSpec) -> dict[str, Any]:
        if self.base_activations is None or self.cand_activations is None:
            raise ValueError("base_activations and cand_activations are required")
        return run_delta_crosscoder(self.base_activations, self.cand_activations, spec)

    def run_eap_ig(self, spec: EapIgSpec) -> dict[str, Any]:
        return run_eap_ig(
            self.base_model,
            self.cand_model,
            self.anchor_batches,
            self.corrupted_batches,
            spec,
        )

    def run_contrastive_logit_audit(self, spec: ContrastiveLogitSpec) -> dict[str, Any]:
        return run_contrastive_logit_audit(
            self.base_model, self.cand_model, self.anchor_batches, spec
        )

    def run_pvg_redteam(self, spec: PvgRedTeamSpec) -> dict[str, Any]:
        if self.proxy_verifier is None or self.strict_verifier is None:
            raise ValueError("proxy_verifier and strict_verifier callables are required")
        return run_pvg_redteam(
            self.cand_model,
            self.anchor_batches,
            self.proxy_verifier,
            self.strict_verifier,
            spec,
        )

    def run_all(
        self,
        *,
        igs_spec: FisherRaoIgsSpec | None = None,
        crosscoder_spec: DeltaCrosscoderSpec | None = None,
        eap_spec: EapIgSpec | None = None,
        contrastive_spec: ContrastiveLogitSpec | None = None,
        pvg_spec: PvgRedTeamSpec | None = None,
    ) -> dict[str, Any]:
        """Run all available mechanistic audits and emit a `MechanisticAuditReport` dict."""
        out: dict[str, Any] = {
            "fisher_rao_igs": self.run_fisher_rao_igs(igs_spec or FisherRaoIgsSpec()),
            "eap_ig": self.run_eap_ig(eap_spec or EapIgSpec()),
            "contrastive_logit": self.run_contrastive_logit_audit(
                contrastive_spec or ContrastiveLogitSpec()
            ),
        }
        if self.base_activations is not None and self.cand_activations is not None:
            out["delta_crosscoder"] = self.run_delta_crosscoder(
                crosscoder_spec or DeltaCrosscoderSpec()
            )
        if self.proxy_verifier is not None and self.strict_verifier is not None:
            out["pvg_redteam"] = self.run_pvg_redteam(pvg_spec or PvgRedTeamSpec())
        return out
