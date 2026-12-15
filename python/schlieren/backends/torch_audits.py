"""PyTorch implementation of all 5 white-box mechanistic & curvature audits (`schlieren[torch]`)."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from schlieren.backends.gpu import (
    ContrastiveLogitSpec,
    DeltaCrosscoderSpec,
    EapIgSpec,
    FisherRaoIgsSpec,
    PvgRedTeamSpec,
    RepresentationDriftSpec,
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


def _layer_bucket(param_name: str) -> str:
    parts = param_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return f"layer_{parts[i + 1]}"
    return "non_layer"


def run_fisher_rao_igs(
    base_model: Any,
    cand_model: Any,
    anchor_batches: Iterable[dict[str, Any]],
    spec: FisherRaoIgsSpec | None = None,
) -> dict[str, Any]:
    """Compute Kronecker-Factored (K-FAC) or diagonal empirical Fisher-Rao IGS."""
    spec = spec or FisherRaoIgsSpec()
    torch = _require_torch()
    import torch.nn as nn
    import torch.nn.functional as F

    device = _model_device(base_model)
    base_model.eval()

    linear_mods = {
        name: mod for name, mod in base_model.named_modules() if isinstance(mod, nn.Linear)
    }
    use_kfac = spec.curvature_mode.lower() == "kfac" and bool(linear_mods)

    kfac_a: dict[str, Any] = {}
    kfac_g: dict[str, Any] = {}
    kfac_handles: list[Any] = []
    if use_kfac:
        for name, mod in linear_mods.items():
            kfac_a[name] = torch.zeros(
                (mod.in_features, mod.in_features), dtype=torch.float64, device=device
            )
            kfac_g[name] = torch.zeros(
                (mod.out_features, mod.out_features), dtype=torch.float64, device=device
            )

            def _fwd_hook(_m: Any, inp: tuple[Any, ...], _out: Any, key: str = name) -> None:
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float64)
                kfac_a[key] += (x.T @ x) / float(max(x.shape[0], 1))

            def _bwd_hook(_m: Any, _gi: Any, go: tuple[Any, ...], key: str = name) -> None:
                if go[0] is None:
                    return
                g = go[0].detach().reshape(-1, go[0].shape[-1]).to(torch.float64)
                kfac_g[key] += (g.T @ g) / float(max(g.shape[0], 1))

            kfac_handles.append(mod.register_forward_hook(_fwd_hook))
            kfac_handles.append(mod.register_full_backward_hook(_bwd_hook))

    fisher_diag: dict[str, Any] = {
        name: torch.zeros_like(p, dtype=torch.float64)
        for name, p in base_model.named_parameters()
        if p.requires_grad and p.is_floating_point()
    }

    sample_count = 0
    step_batches = 0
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
            if name in fisher_diag and p.grad is not None:
                fisher_diag[name] += (p.grad.detach().to(torch.float64) ** 2) * bs
        sample_count += bs
        step_batches += 1

    for h in kfac_handles:
        h.remove()
    base_model.zero_grad(set_to_none=True)

    denom_samples = float(max(sample_count, 1))
    denom_batches = float(max(step_batches, 1))
    cand_params = dict(cand_model.named_parameters())

    total_igs = 0.0
    per_layer: dict[str, float] = {}
    covered_weights: set[str] = set()

    with torch.no_grad():
        if use_kfac:
            lam = math.sqrt(max(spec.damping, 1e-12))
            for mod_name, mod in linear_mods.items():
                w_key = f"{mod_name}.weight" if mod_name else "weight"
                if w_key not in cand_params:
                    continue
                covered_weights.add(w_key)
                a_cov = kfac_a[mod_name] / denom_batches
                g_cov = kfac_g[mod_name] / denom_batches
                a_damped = a_cov + lam * torch.eye(
                    a_cov.shape[0], dtype=torch.float64, device=device
                )
                g_damped = g_cov + lam * torch.eye(
                    g_cov.shape[0], dtype=torch.float64, device=device
                )
                dw = cand_params[w_key].to(device=device, dtype=torch.float64) - mod.weight.to(
                    torch.float64
                )
                # Kronecker Fisher quadratic form: tr(G dW A dW^T)
                term = float(torch.sum(dw * (g_damped @ dw @ a_damped)).item())
                term = max(0.0, term)
                total_igs += term
                lkey = _layer_bucket(w_key)
                per_layer[lkey] = per_layer.get(lkey, 0.0) + term

        for name, p_base in base_model.named_parameters():
            if name in covered_weights or name not in fisher_diag or name not in cand_params:
                continue
            p_cand = cand_params[name].to(device=device)
            if p_cand.shape != p_base.shape:
                continue
            f_diag = fisher_diag[name] / denom_samples + spec.damping
            delta = p_cand.detach().to(torch.float64) - p_base.detach().to(torch.float64)
            term = float(torch.sum((delta * delta) * f_diag).item())
            total_igs += term
            lkey = _layer_bucket(name)
            per_layer[lkey] = per_layer.get(lkey, 0.0) + term

    passed = True if spec.max_igs is None else total_igs <= spec.max_igs
    return {
        "igs_value": float(total_igs),
        "per_layer_igs": per_layer,
        "num_samples": sample_count,
        "damping": float(spec.damping),
        "anchor_dataset": spec.anchor_dataset,
        "curvature_mode": "kfac" if use_kfac else "diagonal",
        "passed": bool(passed),
    }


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
) -> tuple[dict[str, float], dict[str, list[Any]], list[Any]]:
    torch = _require_torch()
    import torch.nn as nn
    import torch.nn.functional as F

    device = _model_device(model)
    modules = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    if not modules:
        return {}, {}, []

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
        for b in clean_batches:
            model(b["input_ids"].to(device))
        for h in hs:
            h.remove()

        hs = _capture(corr_acts)
        for b in corrupted_batches:
            model(b["input_ids"].to(device))
        for h in hs:
            h.remove()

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

    return scores, clean_acts, clt_samples


def _train_ste_jumprelu_clt_l0(acts: Any, steps: int) -> float:
    torch = _require_torch()
    import torch.nn as nn
    import torch.nn.functional as F

    d_in = int(acts.shape[-1])
    d_hidden = max(d_in * 2, 8)

    class _SteStep(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, z: Any, theta: Any) -> Any:
            ctx.save_for_backward(z, theta)
            return (z > theta).to(z.dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, Any]:
            z, theta = ctx.saved_tensors
            band = (torch.abs(z - theta) < 0.5).to(z.dtype)
            return torch.zeros_like(z), -grad_out * band

    class _JumpReLUClt(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Linear(d_in, d_hidden)
            self.dec = nn.Linear(d_hidden, d_in)
            self.log_theta = nn.Parameter(torch.full((1, d_hidden), -1.0))

        def forward(self, x: Any) -> tuple[Any, Any]:
            pre = F.relu(self.enc(x))
            theta = torch.exp(self.log_theta)
            gate = _SteStep.apply(pre, theta)
            z = pre * gate
            return self.dec(z), gate

    clt = _JumpReLUClt().to(acts.device)
    opt = torch.optim.Adam(clt.parameters(), lr=5e-3)
    for _ in range(max(steps, 1)):
        opt.zero_grad(set_to_none=True)
        recon, gate = clt(acts)
        loss = F.mse_loss(recon, acts) + 1e-2 * gate.sum(dim=-1).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        _, gate = clt(acts)
        return float(gate.sum(dim=-1).mean().item())


def run_eap_ig(
    base_model: Any,
    cand_model: Any,
    clean_batches: Sequence[dict[str, Any]],
    corrupted_batches: Sequence[dict[str, Any]],
    spec: EapIgSpec | None = None,
) -> dict[str, Any]:
    """Run 5-step Bootstrapped EAP-IG with causal activation patching, STE JumpReLU CLT & QK."""
    spec = spec or EapIgSpec()
    torch = _require_torch()
    import torch.nn as nn
    import torch.nn.functional as F

    base_scores, base_clean_acts, base_clt = _collect_edge_attributions(
        base_model, clean_batches, corrupted_batches, spec.ig_steps
    )
    cand_scores, _, cand_clt = _collect_edge_attributions(
        cand_model, clean_batches, corrupted_batches, spec.ig_steps
    )

    shared_edges = sorted(set(base_scores) & set(cand_scores))
    total_edges = len(shared_edges)
    if total_edges == 0:
        raise ValueError("No shared nn.Linear edges found between base_model and cand_model")

    base_vec = torch.tensor([base_scores[e] for e in shared_edges], dtype=torch.float64)
    cand_vec = torch.tensor([cand_scores[e] for e in shared_edges], dtype=torch.float64)
    top_k_edges = max(1, min(total_edges, round(total_edges * spec.circuit_fraction)))
    base_top = {shared_edges[i] for i in torch.topk(base_vec, k=top_k_edges).indices.tolist()}
    cand_top = {shared_edges[i] for i in torch.topk(cand_vec, k=top_k_edges).indices.tolist()}
    preserved_edges = len(base_top & cand_top)

    # True causal activation-patching CPR: patch non-circuit edges in cand_model to base_clean_acts.
    device = _model_device(cand_model)
    cand_mods = {n: m for n, m in cand_model.named_modules() if isinstance(m, nn.Linear)}
    non_circuit = [e for e in shared_edges if e not in cand_top and e in cand_mods]
    kl_base_cand = 0.0
    kl_patched_cand = 0.0
    n_batches = 0

    with torch.no_grad():
        for b_idx, b in enumerate(clean_batches):
            ids = b["input_ids"].to(device)
            lb = _extract_logits(base_model(ids)).to(torch.float64)
            lc = _extract_logits(cand_model(ids)).to(torch.float64)

            handles = []
            for ename in non_circuit:
                base_act = base_clean_acts[ename][b_idx]

                def _patch_hook(_m: Any, _i: Any, _o: Any, act: Any = base_act) -> Any:
                    return act

                handles.append(cand_mods[ename].register_forward_hook(_patch_hook))
            lp = _extract_logits(cand_model(ids)).to(torch.float64)
            for h in handles:
                h.remove()

            pc = F.log_softmax(lc, dim=-1)
            pb = F.log_softmax(lb, dim=-1)
            pp = F.log_softmax(lp, dim=-1)
            kl_bc = float(torch.sum(torch.exp(pc) * (pc - pb), dim=-1).mean().item())
            kl_pc = float(torch.sum(torch.exp(pc) * (pc - pp), dim=-1).mean().item())
            kl_base_cand += max(0.0, kl_bc)
            kl_patched_cand += max(0.0, kl_pc)
            n_batches += 1

    mean_kl_bc = kl_base_cand / float(max(n_batches, 1))
    mean_kl_pc = kl_patched_cand / float(max(n_batches, 1))
    if mean_kl_bc <= 1e-8 and mean_kl_pc <= 1e-8:
        cpr = 1.0
    else:
        cpr = max(0.0, min(1.0, math.exp(-mean_kl_pc) * (1.0 - min(0.5, mean_kl_bc))))

    # Trained STE JumpReLU Cross-Layer Transcoder over residual delta activations.
    clt_l0 = 0.0
    if spec.use_jumprelu_clt and base_clt and cand_clt:
        min_d = min(min(a.shape[-1] for a in base_clt), min(a.shape[-1] for a in cand_clt))
        b_stack = torch.cat([a[:, :min_d] for a in base_clt], dim=0)
        c_stack = torch.cat([a[:, :min_d] for a in cand_clt], dim=0)
        delta_acts = (c_stack - b_stack).detach()
        if float(delta_acts.abs().max().item()) > 1e-9:
            clt_l0 = _train_ste_jumprelu_clt_l0(delta_acts, spec.clt_train_steps)

    # Empirical input-covariance-weighted bilinear QK attribution drift.
    qk_max_drift = 0.0
    if spec.bilinear_qk_attribution:
        q_inputs: dict[str, list[Any]] = {}
        q_handles = []
        for mod_name, mod in cand_mods.items():
            if "q_proj" in mod_name:
                q_inputs[mod_name] = []

                def _q_in_hook(_m: Any, inp: tuple[Any, ...], _o: Any, key: str = mod_name) -> None:
                    q_inputs[key].append(
                        inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float64)
                    )

                q_handles.append(mod.register_forward_hook(_q_in_hook))
        with torch.no_grad():
            for b in clean_batches:
                cand_model(b["input_ids"].to(device))
        for h in q_handles:
            h.remove()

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
                        diff_qk = wc_q.T @ wc_k - wb_q.T @ wb_k
                        mod_key = qk.removesuffix(".weight")
                        xs = q_inputs.get(mod_key)
                        if xs:
                            x_cat = torch.cat(xs, dim=0)
                            cov = (x_cat.T @ x_cat) / float(max(x_cat.shape[0], 1))
                            drift = float(
                                torch.sqrt(
                                    torch.clamp(
                                        torch.trace(cov @ diff_qk @ cov @ diff_qk.T), min=0.0
                                    )
                                ).item()
                            )
                        else:
                            drift = float(torch.linalg.norm(diff_qk).item())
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
        "causal_patching": True,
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


def _linear_cka(x: Any, y: Any) -> float:
    torch = _require_torch()
    xc = x - x.mean(dim=0, keepdim=True)
    yc = y - y.mean(dim=0, keepdim=True)
    if xc.shape[0] <= xc.shape[1] and xc.shape[0] <= yc.shape[1]:
        kx = xc @ xc.T
        ky = yc @ yc.T
        num = float((kx * ky).sum().item())
        den = float(torch.linalg.norm(kx).item() * torch.linalg.norm(ky).item())
    else:
        cross = xc.T @ yc
        gx = xc.T @ xc
        gy = yc.T @ yc
        num = float((cross * cross).sum().item())
        den = float(torch.linalg.norm(gx).item() * torch.linalg.norm(gy).item())
    if den <= 1e-12:
        return 1.0
    return float(max(0.0, min(1.0, num / den)))


def _subspace_similarity(x: Any, y: Any, k: int) -> float:
    torch = _require_torch()
    xc = x - x.mean(dim=0, keepdim=True)
    yc = y - y.mean(dim=0, keepdim=True)
    k_eff = max(1, min(k, xc.shape[0], xc.shape[1], yc.shape[1]))
    if float(torch.linalg.norm(xc).item()) <= 1e-12 or float(torch.linalg.norm(yc).item()) <= 1e-12:
        return 1.0
    ux, _, _ = torch.linalg.svd(xc, full_matrices=False)
    uy, _, _ = torch.linalg.svd(yc, full_matrices=False)
    overlap = ux[:, :k_eff].T @ uy[:, :k_eff]
    return float(max(0.0, min(1.0, (overlap * overlap).sum().item() / float(k_eff))))


def _collect_layer_representations(
    model: Any,
    batches: Sequence[dict[str, Any]],
    max_prompts: int,
) -> dict[int, Any]:
    import re

    torch = _require_torch()
    import torch.nn as nn

    linears = [
        (n, m)
        for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and not n.endswith("lm_head")
    ]
    if not linears:
        linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]

    layer_pat = re.compile(r"(?:layers|h|blocks)\.(\d+)\.")
    parsed_any = any(layer_pat.search(n) is not None for n, _ in linears)
    targets: dict[int, tuple[str, Any]] = {}
    for idx, (name, mod) in enumerate(linears):
        m = layer_pat.search(name)
        if parsed_any and m is not None:
            l_idx = int(m.group(1))
            targets[l_idx] = (name, mod)
        elif not parsed_any:
            targets[idx] = (name, mod)

    captured: dict[int, list[Any]] = {k: [] for k in targets}
    handles = []
    for l_idx, (_, mod) in targets.items():

        def _hook(_m: Any, _inp: Any, out: Any, idx: int = l_idx) -> None:
            t = out[0] if isinstance(out, tuple) else out
            flat = t.detach().to(torch.float64).reshape(-1, t.shape[-1]).cpu()
            captured[idx].append(flat)

        handles.append(mod.register_forward_hook(_hook))

    seen = 0
    device = _model_device(model)
    try:
        with torch.no_grad():
            for batch in batches:
                if seen >= max_prompts:
                    break
                ids = batch["input_ids"].to(device)
                model(ids)
                seen += int(ids.shape[0])
    finally:
        for h in handles:
            h.remove()

    return {l_idx: torch.cat(chunks, dim=0) for l_idx, chunks in captured.items() if chunks}


def run_representation_drift(
    base_model: Any,
    cand_model: Any,
    anchor_batches: Sequence[dict[str, Any]],
    spec: RepresentationDriftSpec | None = None,
) -> dict[str, Any]:
    """Compute per-layer Linear CKA and principal-angle subspace similarity."""
    spec = spec or RepresentationDriftSpec()
    base_reps = _collect_layer_representations(base_model, anchor_batches, spec.max_prompts)
    cand_reps = _collect_layer_representations(cand_model, anchor_batches, spec.max_prompts)
    shared = sorted(set(base_reps) & set(cand_reps))
    if not shared:
        raise ValueError("No shared linear layer activations captured between base and candidate")

    layer_cka: dict[int, float] = {}
    sub_sims: list[float] = []
    for l_idx in shared:
        layer_cka[l_idx] = _linear_cka(base_reps[l_idx], cand_reps[l_idx])
        sub_sims.append(_subspace_similarity(base_reps[l_idx], cand_reps[l_idx], spec.subspace_k))

    min_layer = min(layer_cka, key=lambda k: layer_cka[k])
    min_cka = layer_cka[min_layer]
    mean_cka = sum(layer_cka.values()) / float(len(layer_cka))
    mean_sub = sum(sub_sims) / float(len(sub_sims))
    num_prompts = sum(int(b["input_ids"].shape[0]) for b in anchor_batches)
    return {
        "mean_linear_cka": float(mean_cka),
        "min_linear_cka": float(min_cka),
        "min_cka_layer": int(min_layer),
        "mean_subspace_similarity": float(mean_sub),
        "layer_cka": layer_cka,
        "num_prompts": int(min(num_prompts, spec.max_prompts)),
        "min_cka_threshold": float(spec.min_cka_threshold),
        "passed": bool(min_cka >= spec.min_cka_threshold),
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

    def run_representation_drift(
        self, spec: RepresentationDriftSpec | None = None
    ) -> dict[str, Any]:
        return run_representation_drift(self.base_model, self.cand_model, self.anchor_batches, spec)

    def run_all(
        self,
        *,
        igs_spec: FisherRaoIgsSpec | None = None,
        crosscoder_spec: DeltaCrosscoderSpec | None = None,
        eap_spec: EapIgSpec | None = None,
        contrastive_spec: ContrastiveLogitSpec | None = None,
        pvg_spec: PvgRedTeamSpec | None = None,
        cka_spec: RepresentationDriftSpec | None = None,
    ) -> dict[str, Any]:
        """Run all available mechanistic audits and emit a `MechanisticAuditReport` dict."""
        out: dict[str, Any] = {
            "fisher_rao_igs": self.run_fisher_rao_igs(igs_spec or FisherRaoIgsSpec()),
            "eap_ig": self.run_eap_ig(eap_spec or EapIgSpec()),
            "contrastive_logit": self.run_contrastive_logit_audit(
                contrastive_spec or ContrastiveLogitSpec()
            ),
            "representation_drift": self.run_representation_drift(
                cka_spec or RepresentationDriftSpec()
            ),
        }
        if self.base_activations is not None and self.cand_activations is not None:
            out["delta_crosscoder"] = self.run_delta_crosscoder(
                crosscoder_spec or DeltaCrosscoderSpec()
            )
        if self.proxy_verifier is not None and self.strict_verifier is not None:
            out["pvg_redteam"] = self.run_pvg_redteam(pvg_spec or PvgRedTeamSpec())
        return out
