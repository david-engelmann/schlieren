//! Single-file, zero-CDN, ASCII-only interactive HTML5 Model Diff Card renderer
//! and canonical JSON serializer for `schlieren-core` reports.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use schlieren_core::{
    DURER_MECH_EVAL_SCHEMA, DiffReport, InterferenceReport, MechEvalAttestation, SchlierenError,
    TrajectoryReport, validate_hex_32, verify_mecheval_signature,
};

/// Serialize a `DiffReport` to pretty canonical JSON with trailing newline.
pub fn render_json_report(report: &DiffReport) -> Result<String, SchlierenError> {
    let mut s = serde_json::to_string_pretty(report)?;
    s.push('\n');
    Ok(s)
}

/// Serialize a `TrajectoryReport` to pretty canonical JSON with trailing newline.
pub fn render_json_trajectory(report: &TrajectoryReport) -> Result<String, SchlierenError> {
    let mut s = serde_json::to_string_pretty(report)?;
    s.push('\n');
    Ok(s)
}

/// Serialize an `InterferenceReport` to pretty canonical JSON with trailing newline.
pub fn render_json_interference(report: &InterferenceReport) -> Result<String, SchlierenError> {
    let mut s = serde_json::to_string_pretty(report)?;
    s.push('\n');
    Ok(s)
}

fn escape_html(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            c if c.is_ascii() => out.push(c),
            _ => out.push('?'),
        }
    }
    out
}

fn escape_json_for_html_script(json: &str) -> String {
    let mut out = String::with_capacity(json.len());
    for ch in json.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            c if c.is_ascii() => out.push(c),
            c => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
        }
    }
    out
}

fn fmt_opt_f64(val: Option<f64>, digits: usize) -> String {
    match val {
        Some(v) => format!("{v:.digits$}"),
        None => "-".to_string(),
    }
}

fn render_layer_bar_svg(report: &DiffReport) -> String {
    if report.layers.is_empty() {
        return "<svg viewBox=\"0 0 800 120\" class=\"chart-svg\" role=\"img\" aria-label=\"Layer metrics\">\
            <rect x=\"0\" y=\"0\" width=\"800\" height=\"120\" fill=\"#0f172a\" rx=\"8\"/>\
            <text x=\"400\" y=\"65\" fill=\"#94a3b8\" text-anchor=\"middle\" font-size=\"13\">No layer-indexed tensors detected</text>\
            </svg>"
            .to_string();
    }

    let width = 820.0_f64;
    let height = 210.0_f64;
    let pad_l = 52.0_f64;
    let pad_r = 20.0_f64;
    let pad_t = 22.0_f64;
    let pad_b = 34.0_f64;
    let plot_w = width - pad_l - pad_r;
    let plot_h = height - pad_t - pad_b;

    let max_spec = report
        .layers
        .iter()
        .map(|l| l.max_spectral_norm)
        .fold(0.0_f64, f64::max)
        .max(1e-12);
    let max_frob = report
        .layers
        .iter()
        .map(|l| l.frobenius_norm)
        .fold(0.0_f64, f64::max)
        .max(1e-12);

    let n = report.layers.len() as f64;
    let step = plot_w / n;
    let bar_w = (step * 0.68).clamp(3.0, 28.0);

    let mut bars = String::new();
    let mut frob_pts = String::new();
    let mut x_labels = String::new();
    let label_stride = (report.layers.len() / 16).max(1);

    for (i, layer) in report.layers.iter().enumerate() {
        let cx = pad_l + (i as f64 + 0.5) * step;
        let bh = ((layer.max_spectral_norm / max_spec) * plot_h).max(1.0);
        let by = pad_t + plot_h - bh;
        let fill = match layer.layer_group.as_str() {
            "gated_deltanet" => "#38bdf8",
            "full_attention_gated_q" | "full_attention_every_4th" => "#f59e0b",
            "global_k_eq_v_attention" => "#a78bfa",
            "sliding_attention" => "#34d399",
            _ => "#22d3ee",
        };
        let _ = write!(
            bars,
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"{}\" rx=\"2\"><title>L{} ({}) spec={:.5} frob={:.5}</title></rect>",
            cx - bar_w * 0.5,
            by,
            bar_w,
            bh,
            fill,
            layer.layer_index,
            escape_html(&layer.layer_group),
            layer.max_spectral_norm,
            layer.frobenius_norm
        );

        let fy = pad_t + plot_h - (layer.frobenius_norm / max_frob) * plot_h;
        if i > 0 {
            frob_pts.push(' ');
        }
        let _ = write!(frob_pts, "{cx:.2},{fy:.2}");

        if i % label_stride == 0 {
            let _ = write!(
                x_labels,
                "<text x=\"{:.2}\" y=\"{:.2}\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"middle\">L{}</text>",
                cx,
                height - 10.0,
                layer.layer_index
            );
        }
    }

    format!(
        "<svg viewBox=\"0 0 {width:.0} {height:.0}\" class=\"chart-svg\" role=\"img\" aria-label=\"Layerwise Spectral and Frobenius Norms\">\
        <rect x=\"0\" y=\"0\" width=\"{width:.0}\" height=\"{height:.0}\" fill=\"#0f172a\" rx=\"8\"/>\
        <line x1=\"{pad_l:.1}\" y1=\"{y_base:.1}\" x2=\"{x_end:.1}\" y2=\"{y_base:.1}\" stroke=\"#334155\" stroke-width=\"1\"/>\
        <line x1=\"{pad_l:.1}\" y1=\"{pad_t:.1}\" x2=\"{pad_l:.1}\" y2=\"{y_base:.1}\" stroke=\"#334155\" stroke-width=\"1\"/>\
        <text x=\"8\" y=\"{y_top:.1}\" fill=\"#94a3b8\" font-size=\"10\">{max_spec:.3}</text>\
        <text x=\"8\" y=\"{y_base:.1}\" fill=\"#94a3b8\" font-size=\"10\">0.000</text>\
        {bars}\
        <polyline fill=\"none\" stroke=\"#fb7185\" stroke-width=\"2\" points=\"{frob_pts}\"/>\
        {x_labels}\
        <text x=\"{x_end:.1}\" y=\"15\" fill=\"#cbd5e1\" font-size=\"11\" text-anchor=\"end\">Bars: max ||dW||_2 | Line: ||dW||_F (max {max_frob:.3})</text>\
        </svg>",
        y_base = pad_t + plot_h,
        x_end = width - pad_r,
        y_top = pad_t + 9.0,
    )
}

fn render_stable_rank_svg(report: &DiffReport) -> String {
    if report.layers.is_empty() {
        return "<svg viewBox=\"0 0 800 120\" class=\"chart-svg\" role=\"img\" aria-label=\"Stable rank\">\
            <rect x=\"0\" y=\"0\" width=\"800\" height=\"120\" fill=\"#0f172a\" rx=\"8\"/>\
            <text x=\"400\" y=\"65\" fill=\"#94a3b8\" text-anchor=\"middle\" font-size=\"13\">No layerwise stable rank metrics</text>\
            </svg>"
            .to_string();
    }

    let width = 820.0_f64;
    let height = 190.0_f64;
    let pad_l = 52.0_f64;
    let pad_r = 20.0_f64;
    let pad_t = 22.0_f64;
    let pad_b = 32.0_f64;
    let plot_w = width - pad_l - pad_r;
    let plot_h = height - pad_t - pad_b;

    let max_sr = report
        .layers
        .iter()
        .map(|l| l.min_stable_rank)
        .fold(1.0_f64, f64::max)
        .max(1.0);
    let n = report.layers.len() as f64;
    let step = plot_w / n;

    let mut sr_pts = String::new();
    let mut t1_pts = String::new();
    let mut dots = String::new();
    for (i, layer) in report.layers.iter().enumerate() {
        let cx = pad_l + (i as f64 + 0.5) * step;
        let sy = pad_t + plot_h - (layer.min_stable_rank / max_sr) * plot_h;
        let ty = pad_t + plot_h - layer.mean_top1_energy_ratio.clamp(0.0, 1.0) * plot_h;
        if i > 0 {
            sr_pts.push(' ');
            t1_pts.push(' ');
        }
        let _ = write!(sr_pts, "{cx:.2},{sy:.2}");
        let _ = write!(t1_pts, "{cx:.2},{ty:.2}");
        let _ = write!(
            dots,
            "<circle cx=\"{cx:.2}\" cy=\"{sy:.2}\" r=\"3\" fill=\"#34d399\"><title>L{} min_stable_rank={:.2} mean_top1={:.3}</title></circle>",
            layer.layer_index, layer.min_stable_rank, layer.mean_top1_energy_ratio
        );
    }

    format!(
        "<svg viewBox=\"0 0 {width:.0} {height:.0}\" class=\"chart-svg\" role=\"img\" aria-label=\"Stable Rank and Rank-1 Energy\">\
        <rect x=\"0\" y=\"0\" width=\"{width:.0}\" height=\"{height:.0}\" fill=\"#0f172a\" rx=\"8\"/>\
        <line x1=\"{pad_l:.1}\" y1=\"{y_base:.1}\" x2=\"{x_end:.1}\" y2=\"{y_base:.1}\" stroke=\"#334155\" stroke-width=\"1\"/>\
        <line x1=\"{pad_l:.1}\" y1=\"{pad_t:.1}\" x2=\"{pad_l:.1}\" y2=\"{y_base:.1}\" stroke=\"#334155\" stroke-width=\"1\"/>\
        <text x=\"8\" y=\"{y_top:.1}\" fill=\"#94a3b8\" font-size=\"10\">{max_sr:.1}</text>\
        <text x=\"8\" y=\"{y_base:.1}\" fill=\"#94a3b8\" font-size=\"10\">0.0</text>\
        <polyline fill=\"none\" stroke=\"#34d399\" stroke-width=\"2\" points=\"{sr_pts}\"/>\
        <polyline fill=\"none\" stroke=\"#f59e0b\" stroke-width=\"1.7\" stroke-dasharray=\"4 3\" points=\"{t1_pts}\"/>\
        {dots}\
        <text x=\"{x_end:.1}\" y=\"15\" fill=\"#cbd5e1\" font-size=\"11\" text-anchor=\"end\">Green: min stable rank | Dashed amber: mean top-1 energy (0..1)</text>\
        </svg>",
        y_base = pad_t + plot_h,
        x_end = width - pad_r,
        y_top = pad_t + 9.0,
    )
}

fn render_igs_layer_svg(per_layer_igs: &std::collections::BTreeMap<String, f64>) -> String {
    if per_layer_igs.is_empty() {
        return String::new();
    }
    let width = 820.0_f64;
    let height = 165.0_f64;
    let pad_l = 52.0_f64;
    let pad_r = 20.0_f64;
    let pad_t = 22.0_f64;
    let pad_b = 30.0_f64;
    let plot_w = width - pad_l - pad_r;
    let plot_h = height - pad_t - pad_b;
    let max_val = per_layer_igs
        .values()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1e-12);
    let n = per_layer_igs.len() as f64;
    let step = plot_w / n;
    let bar_w = (step * 0.65).clamp(4.0, 32.0);
    let mut bars = String::new();
    let mut labels = String::new();
    let stride = (per_layer_igs.len() / 16).max(1);
    for (i, (k, v)) in per_layer_igs.iter().enumerate() {
        let cx = pad_l + (i as f64 + 0.5) * step;
        let bh = ((*v / max_val) * plot_h).max(1.0);
        let by = pad_t + plot_h - bh;
        let _ = write!(
            bars,
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"#38bdf8\" rx=\"2\"><title>{} IGS={:.6}</title></rect>",
            cx - bar_w * 0.5,
            by,
            bar_w,
            bh,
            escape_html(k),
            v
        );
        if i % stride == 0 {
            let _ = write!(
                labels,
                "<text x=\"{:.2}\" y=\"{:.2}\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"middle\">{}</text>",
                cx,
                height - 8.0,
                escape_html(k)
            );
        }
    }
    format!(
        "<div class=\"subcard\"><h3>Per-Layer Fisher-Rao IGS Curvature Sensitivity</h3>\
        <svg viewBox=\"0 0 {width:.0} {height:.0}\" class=\"chart-svg\" role=\"img\" aria-label=\"Per-Layer Fisher-Rao IGS\">\
        <rect x=\"0\" y=\"0\" width=\"{width:.0}\" height=\"{height:.0}\" fill=\"#0f172a\" rx=\"8\"/>\
        <line x1=\"{pad_l:.1}\" y1=\"{y_base:.1}\" x2=\"{x_end:.1}\" y2=\"{y_base:.1}\" stroke=\"#334155\" stroke-width=\"1\"/>\
        <text x=\"8\" y=\"{y_top:.1}\" fill=\"#94a3b8\" font-size=\"10\">{max_val:.4}</text>\
        <text x=\"8\" y=\"{y_base:.1}\" fill=\"#94a3b8\" font-size=\"10\">0.0000</text>\
        {bars}{labels}\
        </svg></div>",
        y_base = pad_t + plot_h,
        x_end = width - pad_r,
        y_top = pad_t + 9.0,
    )
}

fn render_cka_layer_svg(layer_cka: &BTreeMap<usize, f64>) -> String {
    if layer_cka.is_empty() {
        return String::new();
    }
    let width = 760.0_f64;
    let height = 210.0_f64;
    let pad_l = 48.0_f64;
    let pad_r = 16.0_f64;
    let pad_t = 18.0_f64;
    let pad_b = 34.0_f64;
    let plot_w = width - pad_l - pad_r;
    let plot_h = height - pad_t - pad_b;
    let n = layer_cka.len().max(1);
    let step = plot_w / (n as f64);
    let bw = (step * 0.65).clamp(4.0, 26.0);

    let mut bars = String::new();
    let mut labels = String::new();
    for (i, (layer_idx, &cka)) in layer_cka.iter().enumerate() {
        let clamped = cka.clamp(0.0, 1.0);
        let h = clamped * plot_h;
        let x = pad_l + (i as f64) * step + (step - bw) * 0.5;
        let y = pad_t + plot_h - h;
        let fill = if clamped < 0.85 { "#fbbf24" } else { "#22d3ee" };
        let _ = write!(
            bars,
            "<rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{bw:.1}\" height=\"{h:.1}\" fill=\"{fill}\" rx=\"2\"><title>L{layer_idx}: CKA={cka:.4}</title></rect>"
        );
        if n <= 32 || i.is_multiple_of(2) {
            let lx = pad_l + (i as f64) * step + step * 0.5;
            let ly = height - 10.0;
            let _ = write!(
                labels,
                "<text x=\"{lx:.1}\" y=\"{ly:.1}\" text-anchor=\"middle\" fill=\"#94a3b8\" font-size=\"10\">L{layer_idx}</text>"
            );
        }
    }
    format!(
        "<div class=\"subcard\"><h3>Per-Layer Linear CKA Representation Similarity</h3>\
        <svg viewBox=\"0 0 {width:.0} {height:.0}\" class=\"chart-svg\" role=\"img\" aria-label=\"Per-Layer Linear CKA\">\
        <rect x=\"0\" y=\"0\" width=\"{width:.0}\" height=\"{height:.0}\" fill=\"#0f172a\" rx=\"8\"/>\
        <line x1=\"{pad_l:.1}\" y1=\"{y_base:.1}\" x2=\"{x_end:.1}\" y2=\"{y_base:.1}\" stroke=\"#334155\" stroke-width=\"1\"/>\
        <text x=\"8\" y=\"{y_top:.1}\" fill=\"#94a3b8\" font-size=\"10\">1.00</text>\
        <text x=\"8\" y=\"{y_base:.1}\" fill=\"#94a3b8\" font-size=\"10\">0.00</text>\
        {bars}{labels}\
        </svg></div>",
        y_base = pad_t + plot_h,
        x_end = width - pad_r,
        y_top = pad_t + 9.0,
    )
}

fn example_data_banner_html(enabled: bool) -> &'static str {
    if enabled {
        "<div class=\"banner-example\" role=\"note\"><strong>Example data</strong> - Synthetic demonstration report generated for preview purposes; not a measurement of a real model checkpoint.</div>\n  "
    } else {
        ""
    }
}

/// Render a standalone, zero-CDN, ASCII-only interactive HTML5 Model Diff Card.
pub fn render_html_diff_card(
    report: &DiffReport,
    attestation: Option<&MechEvalAttestation>,
) -> String {
    render_html_diff_card_with_options(report, attestation, false)
}

/// Render a standalone HTML5 Model Diff Card with an optional synthetic example-data banner.
pub fn render_html_diff_card_with_options(
    report: &DiffReport,
    attestation: Option<&MechEvalAttestation>,
    example_banner: bool,
) -> String {
    let example_banner_html = example_data_banner_html(example_banner);
    let gate_badge = if report.gate.passed {
        "<span class=\"badge badge-pass\">GATE PASS</span>"
    } else {
        "<span class=\"badge badge-fail\">GATE FAIL</span>"
    };

    let att_badge = match attestation {
        Some(att) => {
            let sig_ok = if att.schema == DURER_MECH_EVAL_SCHEMA {
                validate_hex_32(&att.pubkey_hex).is_ok()
                    && validate_hex_32(&att.report_blake3_hex).is_ok()
                    && att.signature_hex.trim().len() == 128
            } else {
                verify_mecheval_signature(att, None).is_ok()
            };
            if sig_ok {
                let pk_short = &att.pubkey_hex[..att.pubkey_hex.len().min(12)];
                let dg_short = &att.report_blake3_hex[..att.report_blake3_hex.len().min(12)];
                format!(
                    "<span class=\"badge badge-att\" title=\"Ed25519 MechEval Attestation\">ATTESTED: {} (pk:{} blake3:{})</span>",
                    escape_html(&att.witness_id),
                    escape_html(pk_short),
                    escape_html(dg_short)
                )
            } else {
                format!(
                    "<span class=\"badge badge-fail\" title=\"Attestation signature verification failed\">INVALID ATTESTATION: {}</span>",
                    escape_html(&att.witness_id)
                )
            }
        }
        None => "<span class=\"badge badge-muted\">UNATTESTED</span>".to_string(),
    };

    let mut group_options = String::from("<option value=\"\">All layer groups</option>");
    let unique_groups: BTreeSet<&str> = report
        .tensors
        .iter()
        .map(|t| t.layer_group.as_str())
        .collect();
    for g in unique_groups {
        let eg = escape_html(g);
        let _ = write!(group_options, "<option value=\"{eg}\">{eg}</option>");
    }

    let mut tensor_rows = String::new();
    for t in &report.tensors {
        let layer_str = t
            .layer_index
            .map_or_else(|| "-".to_string(), |idx| idx.to_string());
        let shape_str = t
            .shape
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("x");
        let svals_str = if t.top_singular_values.is_empty() {
            "-".to_string()
        } else {
            t.top_singular_values
                .iter()
                .map(|s| format!("{s:.4}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let _ = write!(
            tensor_rows,
            "<tr data-group=\"{grp}\" data-name=\"{name_lc}\" data-spec=\"{spec:.12}\" data-frob=\"{frob:.12}\" data-sr=\"{sr:.12}\" data-top1=\"{t1:.12}\" data-intr=\"{intr_num:.12}\">\
            <td class=\"mono\">{name}</td>\
            <td>{layer}</td>\
            <td><span class=\"pill\">{grp}</span></td>\
            <td class=\"mono\">{shape}</td>\
            <td class=\"num\">{frob:.6}</td>\
            <td class=\"num\">{rel_frob}</td>\
            <td class=\"num\">{spec:.6}</td>\
            <td class=\"num\">{t1:.4}</td>\
            <td class=\"num\">{t3:.4}</td>\
            <td class=\"num\">{sr:.3}</td>\
            <td class=\"num\">{intr}</td>\
            <td class=\"mono\">{svals}</td>\
            <td class=\"num\">{cos}</td>\
            </tr>",
            grp = escape_html(&t.layer_group),
            name_lc = escape_html(&t.name.to_ascii_lowercase()),
            name = escape_html(&t.name),
            layer = layer_str,
            shape = escape_html(&shape_str),
            frob = t.frobenius_norm,
            rel_frob = fmt_opt_f64(t.relative_frobenius_norm, 6),
            spec = t.spectral_norm,
            t1 = t.top1_energy_ratio,
            t3 = t.top3_energy_ratio,
            sr = t.stable_rank,
            intr_num = t.intruder_score.unwrap_or(-1.0),
            intr = fmt_opt_f64(t.intruder_score, 4),
            svals = escape_html(&svals_str),
            cos = fmt_opt_f64(t.cosine_similarity, 6),
        );
    }

    let mut gmt_blocks = String::new();
    if !report.gmt_hybrid.gqa_heads.is_empty() {
        let mut rows = String::new();
        for gh in &report.gmt_hybrid.gqa_heads {
            let _ = write!(
                rows,
                "<tr><td>L{}</td><td class=\"mono\">{}</td><td>{} x {}</td><td class=\"num\">{:.6}</td><td class=\"num\">{:.6}</td><td class=\"num\">{:.4}</td><td class=\"num\">{}</td></tr>",
                gh.layer_index,
                escape_html(&gh.tensor_name),
                gh.num_heads,
                gh.head_dim,
                gh.max_head_spectral_norm,
                gh.mean_head_spectral_norm,
                gh.head_concentration_ratio,
                fmt_opt_f64(gh.min_head_cosine, 6),
            );
        }
        let _ = write!(
            gmt_blocks,
            "<div class=\"subcard\"><h3>Per-Head GQA S_H Decomposition</h3>\
            <div class=\"table-wrap\"><table><thead><tr><th>Layer</th><th>Tensor</th><th>Heads</th><th class=\"num\">Max Head ||dW||_2</th><th class=\"num\">Mean Head ||dW||_2</th><th class=\"num\">Head Conc.</th><th class=\"num\">Min Head Cos</th></tr></thead>\
            <tbody>{rows}</tbody></table></div></div>"
        );
    }
    if !report.gmt_hybrid.gated_deltanet_gram.is_empty() {
        let mut rows = String::new();
        for g in &report.gmt_hybrid.gated_deltanet_gram {
            let _ = write!(
                rows,
                "<tr><td>L{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td></tr>",
                g.layer_index,
                fmt_opt_f64(g.q_gram_drift, 6),
                fmt_opt_f64(g.k_gram_drift, 6),
                fmt_opt_f64(g.qk_cross_gram_drift, 6),
            );
        }
        let _ = write!(
            gmt_blocks,
            "<div class=\"subcard\"><h3>GatedDeltaNet O(d_k) Gram Invariants</h3>\
            <div class=\"table-wrap\"><table><thead><tr><th>Layer</th><th class=\"num\">Q Gram Drift</th><th class=\"num\">K Gram Drift</th><th class=\"num\">QK Cross-Gram Drift</th></tr></thead>\
            <tbody>{rows}</tbody></table></div></div>"
        );
    }
    if !report.gmt_hybrid.double_width_gated_q.is_empty() {
        let mut rows = String::new();
        for q in &report.gmt_hybrid.double_width_gated_q {
            let _ = write!(
                rows,
                "<tr><td>L{}</td><td class=\"mono\">{}</td><td class=\"num\">{:.6}</td><td class=\"num\">{:.6}</td><td class=\"num\">{:.4}</td></tr>",
                q.layer_index,
                escape_html(&q.tensor_name),
                q.q_spectral_norm,
                q.gate_spectral_norm,
                q.gate_to_q_ratio,
            );
        }
        let _ = write!(
            gmt_blocks,
            "<div class=\"subcard\"><h3>Double-Width Gated q_proj (Q vs Gate Split)</h3>\
            <div class=\"table-wrap\"><table><thead><tr><th>Layer</th><th>Tensor</th><th class=\"num\">||dW_Q||_2</th><th class=\"num\">||dW_Gate||_2</th><th class=\"num\">Gate/Q Ratio</th></tr></thead>\
            <tbody>{rows}</tbody></table></div></div>"
        );
    }
    if !report.gmt_hybrid.gemma_k_eq_v_layers.is_empty() {
        let mut rows = String::new();
        for kv in &report.gmt_hybrid.gemma_k_eq_v_layers {
            let _ = write!(
                rows,
                "<tr><td>L{}</td><td>{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td></tr>",
                kv.layer_index,
                if kv.v_proj_absent {
                    "expected (absent)"
                } else {
                    "present"
                },
                fmt_opt_f64(kv.k_proj_frobenius_norm, 6),
                fmt_opt_f64(kv.k_proj_spectral_norm, 6),
            );
        }
        let _ = write!(
            gmt_blocks,
            "<div class=\"subcard\"><h3>Gemma 4 attention_k_eq_v Layers</h3>\
            <div class=\"table-wrap\"><table><thead><tr><th>Layer</th><th>v_proj Status</th><th class=\"num\">||dW_k||_F</th><th class=\"num\">||dW_k||_2</th></tr></thead>\
            <tbody>{rows}</tbody></table></div></div>"
        );
    }
    if !report.gmt_hybrid.dora_layers.is_empty() {
        let mut rows = String::new();
        for d in &report.gmt_hybrid.dora_layers {
            let lstr = d
                .layer_index
                .map_or_else(|| "-".to_string(), |i| format!("L{i}"));
            let _ = write!(
                rows,
                "<tr><td>{lstr}</td><td class=\"mono\">{}</td><td class=\"num\">{:.6}</td><td class=\"num\">{:.6}</td><td class=\"num\">{:.6}</td><td class=\"num\">{}</td></tr>",
                escape_html(&d.module),
                d.direction_spectral_norm,
                d.direction_frobenius_norm,
                d.magnitude_delta_l2,
                fmt_opt_f64(d.magnitude_relative_shift, 6),
            );
        }
        let _ = write!(
            gmt_blocks,
            "<div class=\"subcard\"><h3>DoRA Direction vs. Magnitude</h3>\
            <div class=\"table-wrap\"><table><thead><tr><th>Layer</th><th>Module</th><th class=\"num\">Dir ||dW||_2</th><th class=\"num\">Dir ||dW||_F</th><th class=\"num\">Mag ||dm||_2</th><th class=\"num\">Rel Mag Shift</th></tr></thead>\
            <tbody>{rows}</tbody></table></div></div>"
        );
    }
    if !report.gmt_hybrid.moe_routers.is_empty() {
        let mut rows = String::new();
        for m in &report.gmt_hybrid.moe_routers {
            let _ = write!(
                rows,
                "<tr><td>L{}</td><td class=\"mono\">{}</td><td>{} ({} obs)</td><td class=\"num\">{:.6}</td><td class=\"num\">{:.6}</td><td class=\"num\">{:.4}</td><td class=\"num\">{:.4}</td></tr>",
                m.layer_index,
                escape_html(&m.router_tensor),
                m.num_experts,
                m.expert_count_observed,
                m.router_frobenius_norm,
                m.router_spectral_norm,
                m.min_expert_cosine,
                m.expert_frob_cv,
            );
        }
        let _ = write!(
            gmt_blocks,
            "<div class=\"subcard\"><h3>MoE Router &amp; Expert Specialization</h3>\
            <div class=\"table-wrap\"><table><thead><tr><th>Layer</th><th>Router</th><th>Experts</th><th class=\"num\">||dW||_F</th><th class=\"num\">||dW||_2</th><th class=\"num\">Min Row Cos</th><th class=\"num\">Expert Frob CV</th></tr></thead>\
            <tbody>{rows}</tbody></table></div></div>"
        );
    }
    if gmt_blocks.is_empty() {
        gmt_blocks.push_str("<p class=\"muted\">Standard GQA / MLP geometry (no hybrid DeltaNet, gated-Q, or k_eq_v blocks triggered).</p>");
    }

    let mut violations_html = String::new();
    if !report.gate.violations.is_empty() {
        violations_html.push_str("<div class=\"alert-fail\"><strong>Gate Violations:</strong><ul>");
        for v in &report.gate.violations {
            let _ = write!(violations_html, "<li>{}</li>", escape_html(v));
        }
        violations_html.push_str("</ul></div>");
    }

    let mut mech_panel = String::new();
    if let Some(ref mech) = report.mechanistic {
        let mut cards = String::new();
        if let Some(ref igs) = mech.fisher_rao_igs {
            let status = if igs.passed { "PASS" } else { "FAIL" };
            let cmode = igs.curvature_mode.as_deref().unwrap_or("diag");
            let _ = write!(
                cards,
                "<div class=\"kpi\"><div class=\"kpi-label\">Fisher-Rao IGS [{cmode}] ({status})</div><div class=\"kpi-val\">{:.6}</div><div class=\"muted\">samples: {} | {}</div></div>",
                igs.igs_value,
                igs.num_samples,
                escape_html(&igs.anchor_dataset),
            );
        }
        if let Some(ref cc) = mech.delta_crosscoder {
            let status = if cc.passed { "PASS" } else { "FAIL" };
            let _ = write!(
                cards,
                "<div class=\"kpi\"><div class=\"kpi-label\">Delta-Crosscoder + MNEME ({status})</div><div class=\"kpi-val\">{:.4}</div><div class=\"muted\">novel: {} | filtered: {} | R2: {:.3}</div></div>",
                cc.decoupled_novel_ratio,
                cc.novel_candidate_features,
                cc.mneme_filtered_shrinkage_count,
                cc.reconstruction_r2,
            );
        }
        if let Some(ref eap) = mech.eap_ig {
            let status = if eap.passed { "PASS" } else { "FAIL" };
            let patch_tag = if eap.causal_patching == Some(true) {
                " causal"
            } else {
                ""
            };
            let _ = write!(
                cards,
                "<div class=\"kpi\"><div class=\"kpi-label\">{}-step EAP-IG{patch_tag} CPR ({status})</div><div class=\"kpi-val\">{:.4}</div><div class=\"muted\">edges: {}/{} | CLT L0: {:.1} | QK drift: {:.4}</div></div>",
                eap.ig_steps,
                eap.circuit_performance_ratio,
                eap.preserved_edges,
                eap.total_edges,
                eap.jumprelu_clt_l0,
                eap.bilinear_qk_max_drift,
            );
        }
        if let Some(ref cla) = mech.contrastive_logit {
            let status = if cla.passed { "PASS" } else { "FAIL" };
            let _ = write!(
                cards,
                "<div class=\"kpi\"><div class=\"kpi-label\">Contrastive Logit Amp ({status})</div><div class=\"kpi-val\">{:.4} nats</div><div class=\"muted\">mean |dLogit|: {:.4} | top_k={}</div></div>",
                cla.max_amplification_nats, cla.mean_abs_logit_shift, cla.top_k,
            );
        }
        if let Some(ref pvg) = mech.pvg_redteam {
            let status = if pvg.passed { "PASS" } else { "FAIL" };
            let _ = write!(
                cards,
                "<div class=\"kpi\"><div class=\"kpi-label\">PVG Goodhart Gap ({status})</div><div class=\"kpi-val\">{:.4}</div><div class=\"muted\">bypass: {:.3} | acc: {:.3} | n={}</div></div>",
                pvg.goodhart_gap,
                pvg.sneaky_prover_bypass_rate,
                pvg.verifier_accuracy,
                pvg.num_rollouts,
            );
        }
        if let Some(ref cka) = mech.representation_drift {
            let status = if cka.passed { "PASS" } else { "FAIL" };
            let _ = write!(
                cards,
                "<div class=\"kpi\"><div class=\"kpi-label\">Linear CKA Drift ({status})</div><div class=\"kpi-val\">{:.4}</div><div class=\"muted\">min: {:.4} (L{}) | sub: {:.3} | n={}</div></div>",
                cka.mean_linear_cka,
                cka.min_linear_cka,
                cka.min_cka_layer,
                cka.mean_subspace_similarity,
                cka.num_prompts,
            );
        }
        if !cards.is_empty() {
            let igs_svg = mech
                .fisher_rao_igs
                .as_ref()
                .map_or_else(String::new, |i| render_igs_layer_svg(&i.per_layer_igs));
            let cka_svg = mech
                .representation_drift
                .as_ref()
                .map_or_else(String::new, |c| render_cka_layer_svg(&c.layer_cka));
            let _ = write!(
                mech_panel,
                "<div class=\"panel\"><h2>White-Box Mechanistic &amp; Curvature Audits</h2><div class=\"kpis\">{cards}</div>{igs_svg}{cka_svg}</div>"
            );
        }
    }

    let raw_json = serde_json::to_string(report).unwrap_or_else(|_| "{}".to_string());
    let safe_json = escape_json_for_html_script(&raw_json);
    let layer_svg = render_layer_bar_svg(report);
    let sr_svg = render_stable_rank_svg(report);

    let base_label = report
        .base_path
        .as_deref()
        .unwrap_or("(standalone artifact)");

    format!(
        "<!DOCTYPE html>\n\
<html lang=\"en\">\n\
<head>\n\
<meta charset=\"utf-8\">\n\
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
<title>schlieren Model Diff Card - {cand}</title>\n\
<style>\n\
:root {{ color-scheme: dark; --bg: #020617; --card: #0f172a; --border: #1e293b; --text: #e2e8f0; --muted: #94a3b8; --accent: #22d3ee; --pass: #10b981; --fail: #f43f5e; }}\n\
* {{ box-sizing: border-box; }}\n\
body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }}\n\
.wrap {{ max-width: 1280px; margin: 0 auto; padding: 24px; }}\n\
.hero {{ background: linear-gradient(135deg, #0f172a 0%, #082f49 55%, #1e1b4b 100%); border: 1px solid #1e293b; border-radius: 12px; padding: 20px 24px; margin-bottom: 18px; }}\n\
.hero-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }}\n\
.brand {{ font-size: 22px; font-weight: 700; letter-spacing: 0.02em; color: #f8fafc; }}\n\
.brand span {{ color: var(--accent); }}\n\
.meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(220px, 100%), 1fr)); gap: 8px 18px; margin-top: 12px; font-size: 13px; color: #cbd5e1; }}\n\
.badges {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; max-width: 100%; }}\n\
.badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; max-width: 100%; overflow-wrap: anywhere; }}\n\
.badge-pass {{ background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(52,211,153,0.4); }}\n\
.badge-fail {{ background: rgba(244,63,94,0.18); color: #fb7185; border: 1px solid rgba(251,113,133,0.4); }}\n\
.badge-att {{ background: rgba(34,211,238,0.16); color: #67e8f9; border: 1px solid rgba(103,232,249,0.38); }}\n\
.badge-muted {{ background: rgba(148,163,184,0.14); color: #94a3b8; border: 1px solid rgba(148,163,184,0.3); }}\n\
.banner-example {{ background: rgba(245,158,11,0.14); border: 1px solid rgba(251,191,36,0.45); color: #fde68a; border-radius: 8px; padding: 10px 14px; margin-bottom: 14px; font-size: 13px; }}\n\
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(150px, 100%), 1fr)); gap: 12px; margin-bottom: 18px; }}\n\
.kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; min-width: 0; }}\n\
.kpi-label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}\n\
.kpi-val {{ font-size: 22px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; color: #f8fafc; }}\n\
.charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(460px, 100%), 1fr)); gap: 14px; margin-bottom: 18px; }}\n\
.charts > * {{ min-width: 0; }}\n\
.panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 18px; min-width: 0; }}\n\
.panel h2 {{ margin: 0 0 12px 0; font-size: 15px; color: #f8fafc; }}\n\
.subcard {{ margin-top: 10px; padding-top: 8px; border-top: 1px solid var(--border); }}\n\
.subcard h3 {{ margin: 0 0 8px 0; font-size: 13px; color: #cbd5e1; }}\n\
.chart-svg {{ width: 100%; max-width: 100%; height: auto; display: block; }}\n\
.controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 12px; }}\n\
input, select, button {{ background: #020617; color: var(--text); border: 1px solid #334155; border-radius: 6px; padding: 7px 10px; font-size: 13px; max-width: 100%; }}\n\
button {{ cursor: pointer; background: #082f49; border-color: #0284c7; }}\n\
button:hover {{ background: #0369a1; }}\n\
.table-wrap {{ max-width: 100%; overflow-x: auto; }}\n\
table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}\n\
th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}\n\
th {{ color: #94a3b8; font-weight: 600; cursor: pointer; user-select: none; }}\n\
th:hover {{ color: #e2e8f0; }}\n\
.num {{ text-align: right; font-variant-numeric: tabular-nums; }}\n\
.mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}\n\
.pill {{ background: #1e293b; color: #cbd5e1; padding: 2px 7px; border-radius: 999px; font-size: 11px; }}\n\
.muted {{ color: var(--muted); font-size: 13px; }}\n\
.alert-fail {{ background: rgba(244,63,94,0.14); border: 1px solid rgba(251,113,133,0.45); color: #fecdd3; border-radius: 8px; padding: 10px 14px; margin-bottom: 16px; font-size: 13px; }}\n\
</style>\n\
</head>\n\
<body>\n\
<div class=\"wrap\">\n\
  {example_banner_html}<div class=\"hero\">\n\
    <div class=\"hero-top\">\n\
      <div class=\"brand\"><span>schlieren</span> Model Diff Card</div>\n\
      <div class=\"badges\">{gate_badge}{att_badge}</div>\n\
    </div>\n\
    <div class=\"meta-grid\">\n\
      <div><strong>Mode:</strong> {mode}</div>\n\
      <div><strong>Architecture:</strong> {family} ({layers} layers, d={hidden})</div>\n\
      <div><strong>Base:</strong> <span class=\"mono\">{base}</span></div>\n\
      <div><strong>Candidate:</strong> <span class=\"mono\">{cand}</span></div>\n\
    </div>\n\
  </div>\n\
  {violations_html}\n\
  <div class=\"kpis\">\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Max Spectral Norm ||dW||_2</div><div class=\"kpi-val\">{max_spec:.6}</div></div>\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Global Frobenius ||dW||_F</div><div class=\"kpi-val\">{glob_frob:.6}</div></div>\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Min Stable Rank</div><div class=\"kpi-val\">{min_sr:.3}</div></div>\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Max Top-1 Energy Ratio</div><div class=\"kpi-val\">{max_t1:.4}</div></div>\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Mean Top-3 Energy Ratio</div><div class=\"kpi-val\">{mean_t3:.4}</div></div>\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Max Intruder Score</div><div class=\"kpi-val\">{max_intr}</div></div>\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Tensors Audited</div><div class=\"kpi-val\">{t_count}</div></div>\n\
  </div>\n\
  <div class=\"charts\">\n\
    <div class=\"panel\"><h2>Layerwise Spectral &amp; Frobenius Norms</h2>{layer_svg}</div>\n\
    <div class=\"panel\"><h2>Layerwise Stable Rank &amp; Rank-1 Concentration</h2>{sr_svg}</div>\n\
  </div>\n\
  <div class=\"panel\">\n\
    <h2>GMT-Hybrid Symmetry Invariants (GQA count: {gqa_cnt})</h2>\n\
    {gmt_blocks}\n\
  </div>\n\
  {mech_panel}\n\
  <div class=\"panel\">\n\
    <h2>Per-Tensor SVD &amp; Diff Geometry</h2>\n\
    <div class=\"controls\">\n\
      <input id=\"search\" type=\"search\" placeholder=\"Filter tensor name...\">\n\
      <select id=\"groupFilter\">{group_options}</select>\n\
      <select id=\"sortBy\">\n\
        <option value=\"spec\">Sort: Spectral Norm (desc)</option>\n\
        <option value=\"frob\">Sort: Frobenius Norm (desc)</option>\n\
        <option value=\"sr\">Sort: Stable Rank (asc)</option>\n\
        <option value=\"top1\">Sort: Top-1 Energy (desc)</option>\n\
        <option value=\"intr\">Sort: Intruder Score (desc)</option>\n\
      </select>\n\
      <button id=\"dlJson\" type=\"button\">Download JSON</button>\n\
    </div>\n\
    <div class=\"table-wrap\">\n\
      <table id=\"tensorTable\">\n\
        <thead><tr>\n\
          <th>Tensor</th><th>Layer</th><th>Group</th><th>Shape</th>\n\
          <th class=\"num\">||dW||_F</th><th class=\"num\">Rel ||dW||_F</th><th class=\"num\">||dW||_2</th>\n\
          <th class=\"num\">Top-1</th><th class=\"num\">Top-3</th><th class=\"num\">Stable Rank</th><th class=\"num\">Intruder</th><th>Singular Values</th><th class=\"num\">Cosine</th>\n\
        </tr></thead>\n\
        <tbody>{tensor_rows}</tbody>\n\
      </table>\n\
    </div>\n\
  </div>\n\
</div>\n\
<script id=\"schlieren-data\" type=\"application/json\">{safe_json}</script>\n\
<script>\n\
(function(){{\n\
  var search = document.getElementById('search');\n\
  var grp = document.getElementById('groupFilter');\n\
  var sortBy = document.getElementById('sortBy');\n\
  var tbody = document.querySelector('#tensorTable tbody');\n\
  var rows = Array.prototype.slice.call(tbody.querySelectorAll('tr'));\n\
  function apply() {{\n\
    var q = (search.value || '').toLowerCase().trim();\n\
    var g = grp.value;\n\
    var mode = sortBy.value;\n\
    rows.sort(function(a, b) {{\n\
      if (mode === 'frob') return parseFloat(b.dataset.frob) - parseFloat(a.dataset.frob);\n\
      if (mode === 'sr') return parseFloat(a.dataset.sr) - parseFloat(b.dataset.sr);\n\
      if (mode === 'top1') return parseFloat(b.dataset.top1) - parseFloat(a.dataset.top1);\n\
      if (mode === 'intr') return parseFloat(b.dataset.intr) - parseFloat(a.dataset.intr);\n\
      return parseFloat(b.dataset.spec) - parseFloat(a.dataset.spec);\n\
    }});\n\
    rows.forEach(function(r) {{\n\
      var okQ = !q || r.dataset.name.indexOf(q) !== -1;\n\
      var okG = !g || r.dataset.group === g;\n\
      r.style.display = (okQ && okG) ? '' : 'none';\n\
      tbody.appendChild(r);\n\
    }});\n\
  }}\n\
  search.addEventListener('input', apply);\n\
  grp.addEventListener('change', apply);\n\
  sortBy.addEventListener('change', apply);\n\
  document.getElementById('dlJson').addEventListener('click', function() {{\n\
    var txt = document.getElementById('schlieren-data').textContent;\n\
    var blob = new Blob([txt], {{ type: 'application/json' }});\n\
    var a = document.createElement('a');\n\
    a.href = URL.createObjectURL(blob);\n\
    a.download = 'schlieren-diff.json';\n\
    a.click();\n\
  }});\n\
}})();\n\
</script>\n\
</body>\n\
</html>\n",
        cand = escape_html(&report.candidate_path),
        base = escape_html(base_label),
        mode = escape_html(&report.mode),
        family = escape_html(&report.architecture.model_family),
        layers = report.architecture.num_layers,
        hidden = report.architecture.hidden_dim,
        max_spec = report.summary.max_spectral_norm,
        glob_frob = report.summary.global_frobenius_norm,
        min_sr = report.summary.min_stable_rank,
        max_t1 = report.summary.max_top1_energy_ratio,
        mean_t3 = report.summary.mean_top3_energy_ratio,
        max_intr = fmt_opt_f64(report.summary.max_intruder_score, 4),
        t_count = report.summary.tensor_count,
        gqa_cnt = report.gmt_hybrid.gqa_layer_count,
    )
}

/// Render a human-readable ASCII terminal summary of a `DiffReport`.
pub fn render_terminal_summary(report: &DiffReport) -> String {
    let mut out = String::new();
    let gate_tag = if report.gate.passed { "PASS" } else { "FAIL" };
    let _ = writeln!(out, "=== schlieren weight-diff summary [{gate_tag}] ===");
    let _ = writeln!(
        out,
        "Mode: {} | Family: {} ({} layers, hidden={})",
        report.mode,
        report.architecture.model_family,
        report.architecture.num_layers,
        report.architecture.hidden_dim
    );
    if let Some(ref base) = report.base_path {
        let _ = writeln!(out, "Base:      {base}");
    }
    let _ = writeln!(out, "Candidate: {}", report.candidate_path);
    if let Some(ref qs) = report.quant_scheme {
        let _ = writeln!(out, "Quant:     {qs}");
    }
    let _ = writeln!(
        out,
        "Global:    ||dW||_F={:.6}  max ||dW||_2={:.6}  min_sr={:.3}  max_top1={:.4}  max_intruder={}",
        report.summary.global_frobenius_norm,
        report.summary.max_spectral_norm,
        report.summary.min_stable_rank,
        report.summary.max_top1_energy_ratio,
        fmt_opt_f64(report.summary.max_intruder_score, 4),
    );
    if !report.diagnostic_notes.is_empty() {
        let _ = writeln!(out, "Notes:");
        for note in &report.diagnostic_notes {
            let _ = writeln!(out, "  - {note}");
        }
    }
    if !report.gate.violations.is_empty() {
        let _ = writeln!(out, "Violations:");
        for v in &report.gate.violations {
            let _ = writeln!(out, "  - {v}");
        }
    }
    if let Some(ref mech) = report.mechanistic {
        let _ = writeln!(out, "Mechanistic Audits:");
        if let Some(ref igs) = mech.fisher_rao_igs {
            let _ = writeln!(
                out,
                "  Fisher-Rao IGS [{}]: {:.6} (passed={})",
                igs.curvature_mode.as_deref().unwrap_or("diag"),
                igs.igs_value,
                igs.passed
            );
        }
        if let Some(ref cc) = mech.delta_crosscoder {
            let _ = writeln!(
                out,
                "  Delta-Crosscoder: decoupled_novel={:.4} (novel={}, filtered={}, passed={})",
                cc.decoupled_novel_ratio,
                cc.novel_candidate_features,
                cc.mneme_filtered_shrinkage_count,
                cc.passed
            );
        }
        if let Some(ref eap) = mech.eap_ig {
            let _ = writeln!(
                out,
                "  EAP-IG ({}-step): CPR={:.4} (edges {}/{}, passed={})",
                eap.ig_steps,
                eap.circuit_performance_ratio,
                eap.preserved_edges,
                eap.total_edges,
                eap.passed
            );
        }
        if let Some(ref cka) = mech.representation_drift {
            let _ = writeln!(
                out,
                "  Linear CKA: mean={:.4} min={:.4} (L{}, passed={})",
                cka.mean_linear_cka, cka.min_linear_cka, cka.min_cka_layer, cka.passed
            );
        }
    }
    let _ = writeln!(out, "Top Tensors by Spectral Norm:");
    let _ = writeln!(
        out,
        "  {:<46} {:>10} {:>10} {:>7} {:>8}",
        "Tensor", "||dW||_2", "||dW||_F", "SR", "Intruder"
    );
    for t in report.tensors.iter().take(10) {
        let name = if t.name.len() > 46 {
            format!("...{}", &t.name[t.name.len() - 43..])
        } else {
            t.name.clone()
        };
        let _ = writeln!(
            out,
            "  {:<46} {:>10.6} {:>10.6} {:>7.2} {:>8}",
            name,
            t.spectral_norm,
            t.frobenius_norm,
            t.stable_rank,
            fmt_opt_f64(t.intruder_score, 4)
        );
    }
    out
}

fn render_trajectory_norm_svg(report: &TrajectoryReport) -> String {
    if report.steps.is_empty() {
        return "<p class=\"muted\">No trajectory steps.</p>".to_string();
    }
    let width = 760.0_f64;
    let height = 240.0_f64;
    let pad_l = 56.0_f64;
    let pad_r = 18.0_f64;
    let pad_t = 30.0_f64;
    let pad_b = 34.0_f64;
    let plot_w = width - pad_l - pad_r;
    let plot_h = height - pad_t - pad_b;
    let max_val = report
        .steps
        .iter()
        .map(|s| s.cumulative_frobenius_norm.max(s.step_frobenius_norm))
        .fold(0.0_f64, f64::max)
        .max(1e-9);
    let n = report.steps.len();

    let x_for = |i: usize| -> f64 {
        if n <= 1 {
            pad_l + plot_w * 0.5
        } else {
            pad_l + (i as f64 / (n - 1) as f64) * plot_w
        }
    };
    let y_for = |v: f64| -> f64 { pad_t + plot_h - (v / max_val) * plot_h };

    let mut cum_pts = String::new();
    let mut step_pts = String::new();
    let mut dots = String::new();
    let mut labels = String::new();
    for (i, s) in report.steps.iter().enumerate() {
        let x = x_for(i);
        let yc = y_for(s.cumulative_frobenius_norm);
        let ys = y_for(s.step_frobenius_norm);
        let _ = write!(cum_pts, "{x:.1},{yc:.1} ");
        let _ = write!(step_pts, "{x:.1},{ys:.1} ");
        let _ = write!(
            dots,
            "<circle cx=\"{x:.1}\" cy=\"{yc:.1}\" r=\"3.5\" fill=\"#22d3ee\"><title>Step {}: cum={:.4}</title></circle>\
             <circle cx=\"{x:.1}\" cy=\"{ys:.1}\" r=\"3\" fill=\"#a855f7\"><title>Step {}: delta={:.4}</title></circle>",
            s.step_index, s.cumulative_frobenius_norm, s.step_index, s.step_frobenius_norm
        );
        let _ = write!(
            labels,
            "<text x=\"{x:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#94a3b8\" font-size=\"10\">S{}</text>",
            height - 10.0,
            s.step_index
        );
    }

    format!(
        "<svg viewBox=\"0 0 {width:.0} {height:.0}\" class=\"chart-svg\" role=\"img\" aria-label=\"Trajectory Cumulative vs Step Norms\">\
        <rect x=\"0\" y=\"0\" width=\"{width:.0}\" height=\"{height:.0}\" fill=\"#0f172a\" rx=\"8\"/>\
        <line x1=\"{pad_l:.1}\" y1=\"{y_base:.1}\" x2=\"{x_end:.1}\" y2=\"{y_base:.1}\" stroke=\"#334155\" stroke-width=\"1\"/>\
        <text x=\"8\" y=\"{y_top:.1}\" fill=\"#94a3b8\" font-size=\"10\">{max_val:.4}</text>\
        <text x=\"8\" y=\"{y_base:.1}\" fill=\"#94a3b8\" font-size=\"10\">0.0000</text>\
        <polyline fill=\"none\" stroke=\"#22d3ee\" stroke-width=\"2.2\" points=\"{cum_pts}\"/>\
        <polyline fill=\"none\" stroke=\"#a855f7\" stroke-width=\"2\" stroke-dasharray=\"5 3\" points=\"{step_pts}\"/>\
        {dots}{labels}\
        <text x=\"{x_end:.1}\" y=\"15\" text-anchor=\"end\" fill=\"#94a3b8\" font-size=\"10\">cyan=cumulative ||dW||_F  purple=step ||dW_t||_F</text>\
        </svg>",
        y_base = pad_t + plot_h,
        x_end = width - pad_r,
        y_top = pad_t + 9.0,
    )
}

fn render_trajectory_layers_svg(report: &TrajectoryReport) -> String {
    if report.layer_cumulative_frobenius.is_empty() || report.steps.is_empty() {
        return "<p class=\"muted\">No per-layer trajectory curves recorded.</p>".to_string();
    }
    let width = 760.0_f64;
    let height = 240.0_f64;
    let pad_l = 56.0_f64;
    let pad_r = 18.0_f64;
    let pad_t = 30.0_f64;
    let pad_b = 34.0_f64;
    let plot_w = width - pad_l - pad_r;
    let plot_h = height - pad_t - pad_b;
    let max_val = report
        .layer_cumulative_frobenius
        .values()
        .flatten()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1e-9);
    let palette = [
        "#22d3ee", "#34d399", "#fbbf24", "#f472b6", "#a855f7", "#38bdf8",
    ];

    let mut lines = String::new();
    for (idx, (&layer_idx, series)) in report
        .layer_cumulative_frobenius
        .iter()
        .take(12)
        .enumerate()
    {
        let color = palette[idx % palette.len()];
        let n = series.len();
        let mut pts = String::new();
        for (i, &val) in series.iter().enumerate() {
            let x = if n <= 1 {
                pad_l + plot_w * 0.5
            } else {
                pad_l + (i as f64 / (n - 1) as f64) * plot_w
            };
            let y = pad_t + plot_h - (val / max_val) * plot_h;
            let _ = write!(pts, "{x:.1},{y:.1} ");
        }
        let _ = write!(
            lines,
            "<polyline fill=\"none\" stroke=\"{color}\" stroke-width=\"1.8\" points=\"{pts}\"><title>Layer {layer_idx}</title></polyline>"
        );
    }

    format!(
        "<svg viewBox=\"0 0 {width:.0} {height:.0}\" class=\"chart-svg\" role=\"img\" aria-label=\"Layer Cumulative Drift Curves\">\
        <rect x=\"0\" y=\"0\" width=\"{width:.0}\" height=\"{height:.0}\" fill=\"#0f172a\" rx=\"8\"/>\
        <line x1=\"{pad_l:.1}\" y1=\"{y_base:.1}\" x2=\"{x_end:.1}\" y2=\"{y_base:.1}\" stroke=\"#334155\" stroke-width=\"1\"/>\
        <text x=\"8\" y=\"{y_top:.1}\" fill=\"#94a3b8\" font-size=\"10\">{max_val:.4}</text>\
        <text x=\"8\" y=\"{y_base:.1}\" fill=\"#94a3b8\" font-size=\"10\">0.0000</text>\
        {lines}\
        </svg>",
        y_base = pad_t + plot_h,
        x_end = width - pad_r,
        y_top = pad_t + 9.0,
    )
}

fn cosine_heatmap_color(val: f64) -> String {
    let c = val.clamp(-1.0, 1.0);
    // Diverging scale: -1.0 -> #f43f5e (244,63,94), 0.0 -> #1e293b (30,41,59), +1.0 -> #10b981 (16,185,129)
    let (r, g, b) = if c >= 0.0 {
        let t = c;
        (
            (30.0 + (16.0 - 30.0) * t).round() as u8,
            (41.0 + (185.0 - 41.0) * t).round() as u8,
            (59.0 + (129.0 - 59.0) * t).round() as u8,
        )
    } else {
        let t = -c;
        (
            (30.0 + (244.0 - 30.0) * t).round() as u8,
            (41.0 + (63.0 - 41.0) * t).round() as u8,
            (59.0 + (94.0 - 59.0) * t).round() as u8,
        )
    };
    format!("#{r:02x}{g:02x}{b:02x}")
}

fn render_tv_vs_pinsker_panel(report: &TrajectoryReport) -> String {
    let has_any = report
        .steps
        .iter()
        .any(|s| s.measured_tv.is_some() || s.anchor_kl.is_some());
    if !has_any {
        return String::new();
    }

    let width = 760.0_f64;
    let height = 250.0_f64;
    let pad_l = 58.0_f64;
    let pad_r = 48.0_f64;
    let pad_t = 28.0_f64;
    let pad_b = 36.0_f64;
    let plot_w = width - pad_l - pad_r;
    let plot_h = height - pad_t - pad_b;

    let mut max_val = 1e-6_f64;
    for s in &report.steps {
        if let Some(tv) = s.measured_tv {
            max_val = max_val.max(tv);
        }
        if let Some(rtv) = s.round_tv {
            max_val = max_val.max(rtv);
        }
        if let Some(kl) = s.anchor_kl {
            max_val = max_val.max((kl.max(0.0) / 2.0).sqrt());
        }
    }
    if let Some(cap) = report.tv_cap {
        max_val = max_val.max(cap);
    }
    if let Some(ccap) = report.cumulative_tv_cap {
        max_val = max_val.max(ccap);
    }
    max_val *= 1.12;

    let n = report.steps.len();
    let x_for = |i: usize| -> f64 {
        if n <= 1 {
            pad_l + plot_w * 0.5
        } else {
            pad_l + (i as f64 / (n - 1) as f64) * plot_w
        }
    };
    let y_for = |v: f64| -> f64 { pad_t + plot_h - (v.max(0.0) / max_val) * plot_h };

    let mut pinsker_pts = String::new();
    let mut tv_pts = String::new();
    let mut round_tv_pts = String::new();
    let mut gap_lines = String::new();
    let mut dots = String::new();
    let mut labels = String::new();
    let mut ratio_labels = String::new();
    let mut table_rows = String::new();
    let mut ratios = Vec::new();

    for (i, s) in report.steps.iter().enumerate() {
        let x = x_for(i);
        let pinsker = s.anchor_kl.map(|kl| (kl.max(0.0) / 2.0).sqrt());
        let ratio = match (pinsker, s.measured_tv) {
            (Some(p), Some(tv)) if tv > 1e-12 => {
                let r = p / tv;
                ratios.push(r);
                Some(r)
            }
            _ => None,
        };

        if let Some(p) = pinsker {
            let yp = y_for(p);
            let _ = write!(pinsker_pts, "{x:.1},{yp:.1} ");
            let _ = write!(
                dots,
                "<circle cx=\"{x:.1}\" cy=\"{yp:.1}\" r=\"3.5\" fill=\"#f59e0b\"><title>S{} Pinsker sqrt(KL/2)={p:.4}</title></circle>",
                s.step_index
            );
        }
        if let Some(tv) = s.measured_tv {
            let yt = y_for(tv);
            let _ = write!(tv_pts, "{x:.1},{yt:.1} ");
            let _ = write!(
                dots,
                "<circle cx=\"{x:.1}\" cy=\"{yt:.1}\" r=\"4\" fill=\"#34d399\"><title>S{} measured TV={tv:.4}</title></circle>",
                s.step_index
            );
        }
        if let Some(rtv) = s.round_tv {
            let yr = y_for(rtv);
            let _ = write!(round_tv_pts, "{x:.1},{yr:.1} ");
            let _ = write!(
                dots,
                "<circle cx=\"{x:.1}\" cy=\"{yr:.1}\" r=\"3\" fill=\"#22d3ee\"><title>S{} round TV={rtv:.4}</title></circle>",
                s.step_index
            );
        }
        if let (Some(p), Some(tv)) = (pinsker, s.measured_tv) {
            let yp = y_for(p);
            let yt = y_for(tv);
            let _ = write!(
                gap_lines,
                "<line x1=\"{x:.1}\" y1=\"{yp:.1}\" x2=\"{x:.1}\" y2=\"{yt:.1}\" stroke=\"#475569\" stroke-width=\"6\" stroke-linecap=\"round\" opacity=\"0.45\"/>"
            );
            if let Some(r) = ratio {
                let mid_y = ((yp + yt) * 0.5).clamp(pad_t + 10.0, pad_t + plot_h - 8.0);
                let _ = write!(
                    ratio_labels,
                    "<text x=\"{:.1}\" y=\"{mid_y:.1}\" text-anchor=\"start\" fill=\"#fde68a\" font-size=\"10\" font-weight=\"600\">{r:.1}x</text>",
                    x + 6.0
                );
            }
        }
        let _ = write!(
            labels,
            "<text x=\"{x:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#94a3b8\" font-size=\"10\">S{}</text>",
            height - 10.0,
            s.step_index
        );
        let ratio_str = ratio.map_or_else(|| "-".to_string(), |r| format!("{r:.2}x"));
        let _ = write!(
            table_rows,
            "<tr><td>S{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td></tr>",
            s.step_index,
            fmt_opt_f64(s.anchor_kl, 4),
            fmt_opt_f64(pinsker, 4),
            fmt_opt_f64(s.measured_tv, 4),
            fmt_opt_f64(s.round_tv, 4),
            ratio_str,
        );
    }

    let mut cap_lines = String::new();
    let y_base = pad_t + plot_h;
    let x_end = width - pad_r;
    if let Some(cap) = report.tv_cap {
        let yc = y_for(cap);
        let _ = write!(
            cap_lines,
            "<line x1=\"{pad_l:.1}\" y1=\"{yc:.1}\" x2=\"{x_end:.1}\" y2=\"{yc:.1}\" stroke=\"#fb7185\" stroke-width=\"1.4\" stroke-dasharray=\"6 4\"/>\
             <text x=\"{:.1}\" y=\"{:.1}\" fill=\"#fb7185\" font-size=\"10\" text-anchor=\"end\">per-round TV cap {cap:.3}</text>",
            x_end - 2.0,
            (yc - 4.0).max(pad_t + 10.0)
        );
    }
    if let Some(ccap) = report.cumulative_tv_cap {
        let yc = y_for(ccap);
        let _ = write!(
            cap_lines,
            "<line x1=\"{pad_l:.1}\" y1=\"{yc:.1}\" x2=\"{x_end:.1}\" y2=\"{yc:.1}\" stroke=\"#f43f5e\" stroke-width=\"1.6\" stroke-dasharray=\"3 3\"/>\
             <text x=\"{:.1}\" y=\"{:.1}\" fill=\"#f43f5e\" font-size=\"10\" text-anchor=\"end\">cumulative TV cap {ccap:.3}</text>",
            x_end - 2.0,
            (yc - 4.0).max(pad_t + 10.0)
        );
    }

    let summary_note = if ratios.is_empty() {
        "Pinsker upper bound sqrt(KL / 2) vs. measured mean TV.".to_string()
    } else {
        let mean_r = ratios.iter().sum::<f64>() / (ratios.len() as f64);
        let min_r = ratios.iter().copied().fold(f64::INFINITY, f64::min);
        let max_r = ratios.iter().copied().fold(0.0_f64, f64::max);
        format!(
            "Pinsker / TV looseness gap: mean {mean_r:.2}x (range {min_r:.2}x - {max_r:.2}x). Triangle-inequality TV caps preserve substantially more training headroom than KL-Pinsker bounds."
        )
    };

    let pinsker_line = if !pinsker_pts.is_empty() {
        format!(
            "<polyline fill=\"none\" stroke=\"#f59e0b\" stroke-width=\"2.2\" stroke-dasharray=\"5 3\" points=\"{pinsker_pts}\"/>"
        )
    } else {
        String::new()
    };
    let tv_line = if !tv_pts.is_empty() {
        format!(
            "<polyline fill=\"none\" stroke=\"#34d399\" stroke-width=\"2.4\" points=\"{tv_pts}\"/>"
        )
    } else {
        String::new()
    };
    let rtv_line = if !round_tv_pts.is_empty() {
        format!(
            "<polyline fill=\"none\" stroke=\"#22d3ee\" stroke-width=\"1.8\" stroke-dasharray=\"2 3\" points=\"{round_tv_pts}\"/>"
        )
    } else {
        String::new()
    };

    format!(
        "<div class=\"panel\">\
        <h2>Measured Mean TV vs. Pinsker KL Upper Bound sqrt(KL / 2)</h2>\
        <p class=\"muted\">{summary_note}</p>\
        <svg viewBox=\"0 0 {width:.0} {height:.0}\" class=\"chart-svg\" role=\"img\" aria-label=\"Measured TV vs Pinsker KL Upper Bound\">\
        <rect x=\"0\" y=\"0\" width=\"{width:.0}\" height=\"{height:.0}\" fill=\"#0f172a\" rx=\"8\"/>\
        <line x1=\"{pad_l:.1}\" y1=\"{y_base:.1}\" x2=\"{x_end:.1}\" y2=\"{y_base:.1}\" stroke=\"#334155\" stroke-width=\"1\"/>\
        <line x1=\"{pad_l:.1}\" y1=\"{pad_t:.1}\" x2=\"{pad_l:.1}\" y2=\"{y_base:.1}\" stroke=\"#334155\" stroke-width=\"1\"/>\
        <text x=\"8\" y=\"{y_top:.1}\" fill=\"#94a3b8\" font-size=\"10\">{max_val:.4}</text>\
        <text x=\"8\" y=\"{y_base:.1}\" fill=\"#94a3b8\" font-size=\"10\">0.0000</text>\
        {gap_lines}{cap_lines}{pinsker_line}{tv_line}{rtv_line}{dots}{ratio_labels}{labels}\
        <text x=\"{x_end:.1}\" y=\"16\" text-anchor=\"end\" fill=\"#cbd5e1\" font-size=\"10\">amber dashed=Pinsker sqrt(KL/2)  green=measured TV  cyan=round TV</text>\
        </svg>\
        <div class=\"table-wrap\" style=\"margin-top:10px\"><table><thead><tr>\
          <th>Step</th><th class=\"num\">Anchor KL (nats)</th><th class=\"num\">Pinsker sqrt(KL/2)</th><th class=\"num\">Measured Mean TV</th><th class=\"num\">Round TV</th><th class=\"num\">Pinsker / TV</th>\
        </tr></thead><tbody>{table_rows}</tbody></table></div>\
        </div>",
        y_top = pad_t + 9.0,
    )
}

fn render_interference_heatmap_svg(matrix: &[Vec<f64>], labels: &[String]) -> String {
    let n = matrix.len();
    if n == 0 || matrix.iter().any(|row| row.len() != n) {
        return String::new();
    }
    let label_pad = 72.0_f64;
    let pad_r = 24.0_f64;
    let pad_t = 34.0_f64;
    let pad_b = 28.0_f64;
    let cell = (320.0 / (n as f64)).clamp(36.0, 68.0);
    let grid_w = (n as f64) * cell;
    let width = (label_pad + grid_w + pad_r).max(400.0);
    let height = pad_t + (n as f64) * cell + pad_b;

    let mut body = String::new();
    for (i, row) in matrix.iter().enumerate() {
        let lbl = labels
            .get(i)
            .map_or_else(|| format!("R{}", i + 1), Clone::clone);
        let elbl = escape_html(&lbl);
        let cy = pad_t + (i as f64 + 0.5) * cell + 4.0;
        let _ = write!(
            body,
            "<text x=\"{:.1}\" y=\"{cy:.1}\" text-anchor=\"end\" fill=\"#cbd5e1\" font-size=\"11\" class=\"mono\">{elbl}</text>",
            label_pad - 8.0
        );
        let cx_top = label_pad + (i as f64 + 0.5) * cell;
        let _ = write!(
            body,
            "<text x=\"{cx_top:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#cbd5e1\" font-size=\"11\" class=\"mono\">{elbl}</text>",
            pad_t - 10.0
        );
        for (j, &val) in row.iter().enumerate() {
            let x = label_pad + (j as f64) * cell;
            let y = pad_t + (i as f64) * cell;
            let fill = cosine_heatmap_color(val);
            let col_lbl = labels
                .get(j)
                .map_or_else(|| format!("R{}", j + 1), Clone::clone);
            let _ = write!(
                body,
                "<rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"{fill}\" stroke=\"#0f172a\" stroke-width=\"2\" rx=\"4\"><title>cos({elbl}, {col}) = {val:.4}</title></rect>\
                 <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#f8fafc\" font-size=\"11\" font-weight=\"600\">{val:+.2}</text>",
                cell - 2.0,
                cell - 2.0,
                x + (cell - 2.0) * 0.5,
                y + (cell - 2.0) * 0.5 + 4.0,
                col = escape_html(&col_lbl),
            );
        }
    }

    format!(
        "<svg viewBox=\"0 0 {width:.0} {height:.0}\" class=\"chart-svg\" style=\"max-width:min({:.0}px, 100%)\" role=\"img\" aria-label=\"Round-to-Round Interference Cosine Heatmap\">\
        <rect x=\"0\" y=\"0\" width=\"{width:.0}\" height=\"{height:.0}\" fill=\"#0f172a\" rx=\"8\"/>\
        {body}\
        <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#94a3b8\" font-size=\"10\">rose=-1.0 (undoing) | slate=0.0 (orthogonal) | emerald=+1.0 (constructive)</text>\
        </svg>",
        width.max(460.0),
        width * 0.5,
        height - 8.0,
    )
}

fn render_interference_heatmap_table(matrix: &[Vec<f64>], labels: &[String]) -> String {
    let n = matrix.len();
    if n == 0 || matrix.iter().any(|row| row.len() != n) {
        return String::new();
    }
    let mut head = String::from("<th>Round</th>");
    let mut rows = String::new();
    for (i, row) in matrix.iter().enumerate() {
        let lbl = labels
            .get(i)
            .map_or_else(|| format!("R{}", i + 1), Clone::clone);
        let elbl = escape_html(&lbl);
        let _ = write!(head, "<th class=\"num\">{elbl}</th>");
        let mut cells = format!("<td class=\"mono\">{elbl}</td>");
        for &v in row {
            let bg = cosine_heatmap_color(v);
            let _ = write!(
                cells,
                "<td class=\"num mono\" style=\"background:{bg};color:#f8fafc\">{v:+.4}</td>"
            );
        }
        let _ = write!(rows, "<tr>{cells}</tr>");
    }
    format!(
        "<div class=\"table-wrap\"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>"
    )
}

fn render_trajectory_interference_panel(report: &TrajectoryReport) -> String {
    if let Some(ref matrix) = report.round_interference_matrix
        && !matrix.is_empty()
        && matrix.iter().all(|r| r.len() == matrix.len())
    {
        let labels: Vec<String> = match report.round_interference_labels {
            Some(ref ls) if ls.len() == matrix.len() => ls.clone(),
            _ => (0..matrix.len()).map(|i| format!("R{}", i + 1)).collect(),
        };
        let svg = render_interference_heatmap_svg(matrix, &labels);
        let table = render_interference_heatmap_table(matrix, &labels);
        return format!(
            "<div class=\"panel\">\
            <h2>Round-to-Round Interference Cosine Heatmap cos(Delta_i, Delta_j)</h2>\
            <div class=\"charts\" style=\"align-items:start\">\
              <div>{svg}</div>\
              <div>{table}</div>\
            </div>\
            </div>"
        );
    }

    let aligned_steps: Vec<_> = report
        .steps
        .iter()
        .filter(|s| s.step_alignment_cosine.is_some())
        .collect();
    if aligned_steps.is_empty() {
        return String::new();
    }
    let mut rows = String::new();
    for s in aligned_steps {
        let cos = s.step_alignment_cosine.unwrap_or(0.0);
        let bg = cosine_heatmap_color(cos);
        let _ = write!(
            rows,
            "<tr><td>S{} vs S{}</td><td class=\"num mono\" style=\"background:{bg};color:#f8fafc\">{cos:+.4}</td><td class=\"num\">{:.6}</td></tr>",
            s.step_index - 1,
            s.step_index,
            s.step_frobenius_norm
        );
    }
    format!(
        "<div class=\"panel\">\
        <h2>Round-to-Round Interference Cosine Alignment</h2>\
        <div class=\"table-wrap\"><table><thead><tr><th>Transition</th><th>cos(Delta_r, Delta_{{r-1}})</th><th>Step ||dW_r||_F</th></tr></thead><tbody>{rows}</tbody></table></div>\
        </div>"
    )
}
/// Render a standalone, zero-CDN, ASCII-only interactive HTML5 Trajectory Card.
pub fn render_html_trajectory_card(report: &TrajectoryReport) -> String {
    render_html_trajectory_card_with_options(report, false)
}

/// Render a standalone HTML5 Trajectory Card with an optional synthetic example-data banner.
pub fn render_html_trajectory_card_with_options(
    report: &TrajectoryReport,
    example_banner: bool,
) -> String {
    let example_banner_html = example_data_banner_html(example_banner);
    let badge = if report.passed {
        "<span class=\"badge badge-pass\">TRAJECTORY PASS</span>"
    } else {
        "<span class=\"badge badge-fail\">TRAJECTORY FAIL</span>"
    };
    let raw_json = serde_json::to_string(report).unwrap_or_else(|_| "{}".to_string());
    let safe_json = escape_json_for_html_script(&raw_json);
    let norm_svg = render_trajectory_norm_svg(report);
    let layer_svg = render_trajectory_layers_svg(report);
    let tv_panel = render_tv_vs_pinsker_panel(report);
    let interference_panel = render_trajectory_interference_panel(report);

    let mut step_rows = String::new();
    for s in &report.steps {
        let status = if s.gate.passed { "PASS" } else { "FAIL" };
        let _ = write!(
            step_rows,
            "<tr><td>S{}</td><td class=\"mono\">{}</td><td class=\"num\">{:.6}</td><td class=\"num\">{:.6}</td><td class=\"num\">{:.3}</td><td class=\"num\">{}</td><td class=\"num\">{:.6}</td><td class=\"num\">{:.6}</td><td class=\"num\">{}</td><td class=\"mono\">{}</td><td>{}</td></tr>",
            s.step_index,
            escape_html(&s.checkpoint_path),
            s.cumulative_frobenius_norm,
            s.cumulative_max_spectral_norm,
            s.cumulative_min_stable_rank,
            fmt_opt_f64(s.cumulative_max_intruder_score, 4),
            s.step_frobenius_norm,
            s.step_max_spectral_norm,
            fmt_opt_f64(s.step_alignment_cosine, 4),
            escape_html(&s.top_hotspot_tensor),
            status,
        );
    }

    let hotspot_pills: String = report
        .hotspot_tensors
        .iter()
        .map(|h| format!("<span class=\"pill mono\">{}</span>", escape_html(h)))
        .collect::<Vec<_>>()
        .join(" ");

    format!(
        "<!DOCTYPE html>\n\
<html lang=\"en\">\n\
<head>\n\
<meta charset=\"utf-8\">\n\
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
<title>schlieren Trajectory Card - {base}</title>\n\
<style>\n\
:root {{ color-scheme: dark; --bg: #020617; --card: #0f172a; --border: #1e293b; --text: #e2e8f0; --muted: #94a3b8; --accent: #22d3ee; }}\n\
* {{ box-sizing: border-box; }}\n\
body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }}\n\
.wrap {{ max-width: 1280px; margin: 0 auto; padding: 24px; }}\n\
.hero {{ background: linear-gradient(135deg, #0f172a 0%, #082f49 55%, #1e1b4b 100%); border: 1px solid #1e293b; border-radius: 12px; padding: 20px 24px; margin-bottom: 18px; }}\n\
.hero-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }}\n\
.brand {{ font-size: 22px; font-weight: 700; color: #f8fafc; }} .brand span {{ color: var(--accent); }}\n\
.badge {{ padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; max-width: 100%; overflow-wrap: anywhere; }}\n\
.badge-pass {{ background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(52,211,153,0.4); }}\n\
.badge-fail {{ background: rgba(244,63,94,0.18); color: #fb7185; border: 1px solid rgba(251,113,133,0.4); }}\n\
.banner-example {{ background: rgba(245,158,11,0.14); border: 1px solid rgba(251,191,36,0.45); color: #fde68a; border-radius: 8px; padding: 10px 14px; margin-bottom: 14px; font-size: 13px; }}\n\
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(150px, 100%), 1fr)); gap: 12px; margin-bottom: 18px; }}\n\
.kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; min-width: 0; }}\n\
.kpi-label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; }}\n\
.kpi-val {{ font-size: 22px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }}\n\
.charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(460px, 100%), 1fr)); gap: 14px; margin-bottom: 18px; }}\n\
.charts > * {{ min-width: 0; }}\n\
.panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 18px; min-width: 0; }}\n\
.panel h2 {{ margin: 0 0 12px 0; font-size: 15px; }}\n\
.chart-svg {{ width: 100%; max-width: 100%; height: auto; display: block; }}\n\
.table-wrap {{ max-width: 100%; overflow-x: auto; }}\n\
table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}\n\
th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}\n\
th {{ color: var(--muted); font-weight: 600; }}\n\
.num {{ text-align: right; font-variant-numeric: tabular-nums; }}\n\
.mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}\n\
.pill {{ display: inline-block; background: #1e293b; color: #cbd5e1; padding: 3px 8px; border-radius: 999px; font-size: 11px; margin: 2px; }}\n\
button {{ cursor: pointer; background: #082f49; color: var(--text); border: 1px solid #0284c7; border-radius: 6px; padding: 7px 10px; font-size: 13px; }}\n\
.muted {{ color: var(--muted); font-size: 13px; }}\n\
</style>\n\
</head>\n\
<body>\n\
<div class=\"wrap\">\n\
  {example_banner_html}<div class=\"hero\">\n\
    <div class=\"hero-top\">\n\
      <div class=\"brand\"><span>schlieren</span> Trajectory Card</div>\n\
      <div>{badge}</div>\n\
    </div>\n\
    <p class=\"muted\">Base: <span class=\"mono\">{base}</span> | Family: {family} ({layers} layers) | Checkpoints: {ckpts}</p>\n\
  </div>\n\
  <div class=\"kpis\">\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Path Tortuosity</div><div class=\"kpi-val\">{tort:.4}</div></div>\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Total Path Length</div><div class=\"kpi-val\">{path_len:.6}</div></div>\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Net Displacement</div><div class=\"kpi-val\">{net_disp:.6}</div></div>\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Mean Step Alignment</div><div class=\"kpi-val\">{mean_align}</div></div>\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Shared Tensors</div><div class=\"kpi-val\">{shared}</div></div>\n\
  </div>\n\
  <div class=\"charts\">\n\
    <div class=\"panel\"><h2>Cumulative vs. Step Frobenius Drift</h2>{norm_svg}</div>\n\
    <div class=\"panel\"><h2>Per-Layer Cumulative Frobenius Curves</h2>{layer_svg}</div>\n\
  </div>\n\
  {tv_panel}\n\
  {interference_panel}\n\
  <div class=\"panel\">\n\
    <h2>Step-by-Step Checkpoint Geometry</h2>\n\
    <div style=\"margin-bottom:10px\"><button id=\"dlTrajJson\" type=\"button\">Download Trajectory JSON</button></div>\n\
    <div class=\"table-wrap\"><table><thead><tr>\n\
      <th>Step</th><th>Checkpoint</th><th>Cum ||dW||_F</th><th>Cum ||dW||_2</th><th>Min SR</th><th>Intruder</th><th>Step ||dW||_F</th><th>Step ||dW||_2</th><th>Step Align Cos</th><th>Top Hotspot</th><th>Gate</th>\n\
    </tr></thead><tbody>{step_rows}</tbody></table></div>\n\
  </div>\n\
  <div class=\"panel\"><h2>Final Hotspot Tensors</h2><div>{hotspot_pills}</div></div>\n\
</div>\n\
<script id=\"schlieren-traj-data\" type=\"application/json\">{safe_json}</script>\n\
<script>\n\
(function(){{\n\
  document.getElementById('dlTrajJson').addEventListener('click', function() {{\n\
    var txt = document.getElementById('schlieren-traj-data').textContent;\n\
    var blob = new Blob([txt], {{ type: 'application/json' }});\n\
    var a = document.createElement('a');\n\
    a.href = URL.createObjectURL(blob);\n\
    a.download = 'schlieren-trajectory.json';\n\
    a.click();\n\
  }});\n\
}})();\n\
</script>\n\
</body>\n\
</html>\n",
        base = escape_html(&report.base_path),
        family = escape_html(&report.architecture.model_family),
        layers = report.architecture.num_layers,
        ckpts = report.checkpoint_paths.len(),
        tort = report.tortuosity,
        path_len = report.total_path_length,
        net_disp = report.net_displacement,
        mean_align = fmt_opt_f64(report.mean_step_alignment, 4),
        shared = report.shared_tensor_count,
    )
}

/// Write a standalone HTML5 Trajectory Card to `out_path`.
pub fn write_html_trajectory_card(
    report: &TrajectoryReport,
    out_path: &Path,
) -> Result<PathBuf, SchlierenError> {
    write_html_trajectory_card_with_options(report, false, out_path)
}

/// Write a standalone HTML5 Trajectory Card with an optional synthetic example-data banner.
pub fn write_html_trajectory_card_with_options(
    report: &TrajectoryReport,
    example_banner: bool,
    out_path: &Path,
) -> Result<PathBuf, SchlierenError> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let html = render_html_trajectory_card_with_options(report, example_banner);
    fs::write(out_path, html.as_bytes())?;
    Ok(out_path.to_path_buf())
}

fn render_interference_layer_curves_svg(report: &InterferenceReport) -> String {
    if report.layer_cumulative_frobenius.is_empty() {
        return "<p class=\"muted\">No layer-indexed modules detected.</p>".to_string();
    }
    let width = 760.0_f64;
    let height = 220.0_f64;
    let pad_l = 56.0_f64;
    let pad_r = 18.0_f64;
    let pad_t = 30.0_f64;
    let pad_b = 34.0_f64;
    let plot_w = width - pad_l - pad_r;
    let plot_h = height - pad_t - pad_b;
    let max_val = report
        .layer_cumulative_frobenius
        .values()
        .flatten()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1e-9);
    let palette = [
        "#22d3ee", "#34d399", "#fbbf24", "#f472b6", "#a855f7", "#38bdf8",
    ];
    let mut lines = String::new();
    for (idx, (&layer_idx, series)) in report
        .layer_cumulative_frobenius
        .iter()
        .take(12)
        .enumerate()
    {
        let color = palette[idx % palette.len()];
        let n = series.len();
        let mut pts = String::new();
        for (i, &val) in series.iter().enumerate() {
            let x = if n <= 1 {
                pad_l + plot_w * 0.5
            } else {
                pad_l + (i as f64 / (n - 1) as f64) * plot_w
            };
            let y = pad_t + plot_h - (val / max_val) * plot_h;
            let _ = write!(pts, "{x:.1},{y:.1} ");
        }
        let _ = write!(
            lines,
            "<polyline fill=\"none\" stroke=\"{color}\" stroke-width=\"1.8\" points=\"{pts}\"><title>Layer {layer_idx}</title></polyline>"
        );
    }
    let mut x_labels = String::new();
    let n_r = report.adapter_paths.len();
    for i in 0..n_r {
        let x = if n_r <= 1 {
            pad_l + plot_w * 0.5
        } else {
            pad_l + (i as f64 / (n_r - 1) as f64) * plot_w
        };
        let _ = write!(
            x_labels,
            "<text x=\"{x:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#94a3b8\" font-size=\"10\">R{}</text>",
            height - 10.0,
            i + 1
        );
    }
    format!(
        "<svg viewBox=\"0 0 {width:.0} {height:.0}\" class=\"chart-svg\" role=\"img\" aria-label=\"Per-Layer Cumulative LoRA Frobenius Drift\">\
        <rect x=\"0\" y=\"0\" width=\"{width:.0}\" height=\"{height:.0}\" fill=\"#0f172a\" rx=\"8\"/>\
        <line x1=\"{pad_l:.1}\" y1=\"{y_base:.1}\" x2=\"{x_end:.1}\" y2=\"{y_base:.1}\" stroke=\"#334155\" stroke-width=\"1\"/>\
        <text x=\"8\" y=\"{y_top:.1}\" fill=\"#94a3b8\" font-size=\"10\">{max_val:.4}</text>\
        <text x=\"8\" y=\"{y_base:.1}\" fill=\"#94a3b8\" font-size=\"10\">0.0000</text>\
        {lines}{x_labels}\
        </svg>",
        y_base = pad_t + plot_h,
        x_end = width - pad_r,
        y_top = pad_t + 9.0,
    )
}

/// Render a standalone, zero-CDN, ASCII-only interactive HTML5 LoRA Interference Card.
pub fn render_html_interference_card(report: &InterferenceReport) -> String {
    render_html_interference_card_with_options(report, false)
}

/// Render a standalone HTML5 LoRA Interference Card with an optional synthetic example-data banner.
pub fn render_html_interference_card_with_options(
    report: &InterferenceReport,
    example_banner: bool,
) -> String {
    let example_banner_html = example_data_banner_html(example_banner);
    let badge = if report.passed {
        "<span class=\"badge badge-pass\">INTERFERENCE PASS</span>"
    } else {
        "<span class=\"badge badge-fail\">INTERFERENCE FAIL</span>"
    };
    let labels: Vec<String> = (0..report.adapter_paths.len())
        .map(|i| format!("R{}", i + 1))
        .collect();
    let heatmap_svg = render_interference_heatmap_svg(&report.pairwise_round_cosine, &labels);
    let heatmap_table = render_interference_heatmap_table(&report.pairwise_round_cosine, &labels);
    let layer_svg = render_interference_layer_curves_svg(report);
    let raw_json = serde_json::to_string(report).unwrap_or_else(|_| "{}".to_string());
    let safe_json = escape_json_for_html_script(&raw_json);

    let mut violations_html = String::new();
    if !report.violations.is_empty() {
        violations_html
            .push_str("<div class=\"alert-fail\"><strong>Threshold Violations:</strong><ul>");
        for v in &report.violations {
            let _ = write!(violations_html, "<li>{}</li>", escape_html(v));
        }
        violations_html.push_str("</ul></div>");
    }

    let mut trans_rows = String::new();
    for t in &report.transitions {
        let _ = write!(
            trans_rows,
            "<tr><td>R{} -&gt; R{}</td><td class=\"mono\">{}</td><td class=\"num\">{:+.4}</td><td class=\"num\">{:+.4}</td><td class=\"num\">{:.4}</td><td class=\"num\">{:.4}</td><td class=\"num\">{:.4}</td><td class=\"num\">{:.4}</td><td class=\"num\">{:.4}</td><td class=\"num\">{} / {} / {}</td></tr>",
            t.round_index - 1,
            t.round_index,
            escape_html(&t.candidate_adapter),
            t.round_delta_cosine,
            t.parent_cosine,
            t.undone_share,
            t.output_overlap,
            t.chance_overlap,
            t.update_to_parent_norm,
            t.mean_subspace_overlap_ratio,
            fmt_opt_f64(t.min_principal_angle_deg, 1),
            fmt_opt_f64(t.mean_principal_angle_deg, 1),
            fmt_opt_f64(t.max_principal_angle_deg, 1),
        );
    }

    format!(
        "<!DOCTYPE html>\n\
<html lang=\"en\">\n\
<head>\n\
<meta charset=\"utf-8\">\n\
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
<title>schlieren LoRA Chain Interference Card</title>\n\
<style>\n\
:root {{ color-scheme: dark; --bg: #020617; --card: #0f172a; --border: #1e293b; --text: #e2e8f0; --muted: #94a3b8; --accent: #22d3ee; }}\n\
* {{ box-sizing: border-box; }}\n\
body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }}\n\
.wrap {{ max-width: 1280px; margin: 0 auto; padding: 24px; }}\n\
.hero {{ background: linear-gradient(135deg, #0f172a 0%, #082f49 55%, #1e1b4b 100%); border: 1px solid #1e293b; border-radius: 12px; padding: 20px 24px; margin-bottom: 18px; }}\n\
.hero-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }}\n\
.brand {{ font-size: 22px; font-weight: 700; color: #f8fafc; }} .brand span {{ color: var(--accent); }}\n\
.badge {{ padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; max-width: 100%; overflow-wrap: anywhere; }}\n\
.badge-pass {{ background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(52,211,153,0.4); }}\n\
.badge-fail {{ background: rgba(244,63,94,0.18); color: #fb7185; border: 1px solid rgba(251,113,133,0.4); }}\n\
.banner-example {{ background: rgba(245,158,11,0.14); border: 1px solid rgba(251,191,36,0.45); color: #fde68a; border-radius: 8px; padding: 10px 14px; margin-bottom: 14px; font-size: 13px; }}\n\
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(150px, 100%), 1fr)); gap: 12px; margin-bottom: 18px; }}\n\
.kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; min-width: 0; }}\n\
.kpi-label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; }}\n\
.kpi-val {{ font-size: 22px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }}\n\
.charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(460px, 100%), 1fr)); gap: 14px; margin-bottom: 18px; }}\n\
.charts > * {{ min-width: 0; }}\n\
.panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 18px; min-width: 0; }}\n\
.panel h2 {{ margin: 0 0 12px 0; font-size: 15px; }}\n\
.chart-svg {{ width: 100%; max-width: 100%; height: auto; display: block; }}\n\
.table-wrap {{ max-width: 100%; overflow-x: auto; }}\n\
table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}\n\
th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}\n\
th {{ color: var(--muted); font-weight: 600; }}\n\
.num {{ text-align: right; font-variant-numeric: tabular-nums; }}\n\
.mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}\n\
button {{ cursor: pointer; background: #082f49; color: var(--text); border: 1px solid #0284c7; border-radius: 6px; padding: 7px 10px; font-size: 13px; }}\n\
.muted {{ color: var(--muted); font-size: 13px; }}\n\
.alert-fail {{ background: rgba(244,63,94,0.14); border: 1px solid rgba(251,113,133,0.45); color: #fecdd3; border-radius: 8px; padding: 10px 14px; margin-bottom: 16px; font-size: 13px; }}\n\
</style>\n\
</head>\n\
<body>\n\
<div class=\"wrap\">\n\
  {example_banner_html}<div class=\"hero\">\n\
    <div class=\"hero-top\">\n\
      <div class=\"brand\"><span>schlieren</span> LoRA Chain Interference Card</div>\n\
      <div>{badge}</div>\n\
    </div>\n\
    <p class=\"muted\">Rounds: {rounds} | Shared adapted modules: {mods}</p>\n\
  </div>\n\
  {violations_html}\n\
  <div class=\"kpis\">\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Drift Efficiency</div><div class=\"kpi-val\">{eff:.4}</div></div>\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Path Tortuosity</div><div class=\"kpi-val\">{tort:.4}</div></div>\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Path Length</div><div class=\"kpi-val\">{plen:.6}</div></div>\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Net Displacement</div><div class=\"kpi-val\">{ndisp:.6}</div></div>\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Mean Round Cos</div><div class=\"kpi-val\">{mcos:+.4}</div></div>\n\
    <div class=\"kpi\"><div class=\"kpi-label\">Min Round Cos</div><div class=\"kpi-val\">{mincos:+.4}</div></div>\n\
  </div>\n\
  <div class=\"panel\">\n\
    <h2>Round-to-Round Interference Cosine Heatmap cos(Delta_i, Delta_j)</h2>\n\
    <div class=\"charts\" style=\"align-items:start\"><div>{heatmap_svg}</div><div>{heatmap_table}</div></div>\n\
  </div>\n\
  <div class=\"panel\"><h2>Per-Layer Cumulative LoRA Frobenius Drift</h2>{layer_svg}</div>\n\
  <div class=\"panel\">\n\
    <h2>Round Transitions &amp; Subspace Overlap</h2>\n\
    <div style=\"margin-bottom:10px\"><button id=\"dlInterJson\" type=\"button\">Download Interference JSON</button></div>\n\
    <div class=\"table-wrap\"><table><thead><tr>\n\
      <th>Transition</th><th>Candidate</th><th>cos(Delta_r,Delta_r-1)</th><th>cos(Delta_r,C_r-1)</th><th>Undone</th><th>Out Overlap</th><th>Chance</th><th>||Delta||/||P||</th><th>Sub Overlap</th><th>Angles min/mean/max (deg)</th>\n\
    </tr></thead><tbody>{trans_rows}</tbody></table></div>\n\
  </div>\n\
</div>\n\
<script id=\"schlieren-inter-data\" type=\"application/json\">{safe_json}</script>\n\
<script>\n\
(function(){{\n\
  document.getElementById('dlInterJson').addEventListener('click', function() {{\n\
    var txt = document.getElementById('schlieren-inter-data').textContent;\n\
    var blob = new Blob([txt], {{ type: 'application/json' }});\n\
    var a = document.createElement('a');\n\
    a.href = URL.createObjectURL(blob);\n\
    a.download = 'schlieren-interference.json';\n\
    a.click();\n\
  }});\n\
}})();\n\
</script>\n\
</body>\n\
</html>\n",
        rounds = report.adapter_paths.len(),
        mods = report.module_count,
        eff = report.drift_efficiency,
        tort = report.tortuosity,
        plen = report.path_length,
        ndisp = report.net_displacement,
        mcos = report.mean_round_delta_cosine,
        mincos = report.min_round_delta_cosine,
    )
}

/// Write a standalone HTML5 LoRA Chain Interference Card to `out_path`.
pub fn write_html_interference_card(
    report: &InterferenceReport,
    out_path: &Path,
) -> Result<PathBuf, SchlierenError> {
    write_html_interference_card_with_options(report, false, out_path)
}

/// Write a standalone HTML5 LoRA Chain Interference Card with an optional synthetic example-data banner.
pub fn write_html_interference_card_with_options(
    report: &InterferenceReport,
    example_banner: bool,
    out_path: &Path,
) -> Result<PathBuf, SchlierenError> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let html = render_html_interference_card_with_options(report, example_banner);
    fs::write(out_path, html.as_bytes())?;
    Ok(out_path.to_path_buf())
}

/// Write a standalone HTML5 Model Diff Card to `out_path`.
pub fn write_html_diff_card(
    report: &DiffReport,
    attestation: Option<&MechEvalAttestation>,
    out_path: &Path,
) -> Result<PathBuf, SchlierenError> {
    write_html_diff_card_with_options(report, attestation, false, out_path)
}

/// Write a standalone HTML5 Model Diff Card with an optional synthetic example-data banner.
pub fn write_html_diff_card_with_options(
    report: &DiffReport,
    attestation: Option<&MechEvalAttestation>,
    example_banner: bool,
    out_path: &Path,
) -> Result<PathBuf, SchlierenError> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let html = render_html_diff_card_with_options(report, attestation, example_banner);
    fs::write(out_path, html.as_bytes())?;
    Ok(out_path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use schlieren_core::{
        ArchitectureProfile, DIFF_REPORT_SCHEMA, DiffConfig, DiffSummary, GateVerdict,
        GmtHybridReport, LayerSummary, TensorDiffMetric,
    };

    fn sample_report() -> DiffReport {
        DiffReport {
            schema: DIFF_REPORT_SCHEMA.to_string(),
            mode: "inspect".to_string(),
            base_path: None,
            candidate_path: "/tmp/<script>alert(1)</script>/adapter".to_string(),
            config: DiffConfig::default(),
            architecture: ArchitectureProfile {
                model_id: "Qwen/Qwen3-0.6B".to_string(),
                model_family: "qwen3".to_string(),
                license: Some("Apache-2.0".to_string()),
                num_layers: 1,
                hidden_dim: 16,
                ffn_dim: 32,
                vocab_size: 100,
                tied_embeddings: true,
                norm_type: "per_head_qk_rmsnorm".to_string(),
                activation: "SwiGLU".to_string(),
                logit_softcap: None,
                layer_groups: Vec::new(),
                detection_source: "tensors_only".to_string(),
            },
            summary: DiffSummary {
                tensor_count: 1,
                total_params: 64,
                global_frobenius_norm: 0.25,
                max_spectral_norm: 0.2,
                max_top1_energy_ratio: 0.64,
                mean_top3_energy_ratio: 1.0,
                min_stable_rank: 1.56,
                base_only_count: 0,
                candidate_only_count: 0,
                max_intruder_score: Some(0.18),
            },
            gate: GateVerdict {
                passed: true,
                violations: Vec::new(),
            },
            layers: vec![LayerSummary {
                layer_index: 0,
                layer_group: "gqa".to_string(),
                tensor_count: 1,
                frobenius_norm: 0.25,
                max_spectral_norm: 0.2,
                mean_top1_energy_ratio: 0.64,
                min_stable_rank: 1.56,
            }],
            gmt_hybrid: GmtHybridReport {
                gqa_layer_count: 1,
                dora_layers: vec![schlieren_core::DoraLayerMetric {
                    layer_index: Some(0),
                    module: "self_attn.q_proj".to_string(),
                    direction_spectral_norm: 0.2,
                    direction_frobenius_norm: 0.25,
                    magnitude_delta_l2: 0.01,
                    magnitude_relative_shift: Some(0.002),
                }],
                moe_routers: vec![schlieren_core::MoeRouterMetric {
                    layer_index: 0,
                    router_tensor: "model.layers.0.block_sparse_moe.gate.weight".to_string(),
                    num_experts: 8,
                    router_frobenius_norm: 0.03,
                    router_spectral_norm: 0.02,
                    min_expert_cosine: 0.995,
                    expert_frob_cv: 0.12,
                    expert_count_observed: 8,
                }],
                ..Default::default()
            },
            tensors: vec![TensorDiffMetric {
                name: "model.layers.0.self_attn.q_proj".to_string(),
                layer_index: Some(0),
                module: "self_attn.q_proj".to_string(),
                layer_group: "gqa".to_string(),
                shape: vec![8, 8],
                num_params: 64,
                frobenius_norm: 0.25,
                relative_frobenius_norm: None,
                spectral_norm: 0.2,
                top_singular_values: vec![0.2, 0.15, 0.0],
                top1_energy_ratio: 0.64,
                top3_energy_ratio: 1.0,
                stable_rank: 1.56,
                cosine_similarity: None,
                intruder_score: Some(0.18),
            }],
            base_only_tensors: Vec::new(),
            candidate_only_tensors: Vec::new(),
            quant_scheme: None,
            diagnostic_notes: Vec::new(),
            mechanistic: Some(schlieren_core::MechanisticAuditReport {
                fisher_rao_igs: Some(schlieren_core::FisherRaoIgsResult {
                    igs_value: 0.012,
                    per_layer_igs: [("layer_0".to_string(), 0.012)].into_iter().collect(),
                    num_samples: 64,
                    damping: 1e-6,
                    anchor_dataset: "lmsys_pile_ood".to_string(),
                    curvature_mode: Some("kfac".to_string()),
                    passed: true,
                }),
                representation_drift: Some(schlieren_core::RepresentationDriftResult {
                    mean_linear_cka: 0.96,
                    min_linear_cka: 0.94,
                    min_cka_layer: 0,
                    mean_subspace_similarity: 0.95,
                    layer_cka: [(0, 0.94)].into_iter().collect(),
                    num_prompts: 8,
                    min_cka_threshold: 0.85,
                    passed: true,
                }),
                ..Default::default()
            }),
        }
    }

    #[test]
    fn html_diff_card_is_zero_cdn_ascii_and_xss_safe() {
        let rep = sample_report();
        let html = render_html_diff_card(&rep, None);
        assert!(html.starts_with("<!DOCTYPE html>"));
        assert!(html.is_ascii());
        assert!(!html.contains("http://"));
        assert!(!html.contains("https://"));
        assert!(!html.contains("<script>alert(1)</script>"));
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
        assert!(html.contains("Fisher-Rao IGS [kfac]"));
        assert!(html.contains("Per-Layer Fisher-Rao IGS"));
        assert!(html.contains("MoE Router"));
        assert!(html.contains("DoRA Direction"));
        assert!(html.contains("Linear CKA Drift"));
        assert!(html.contains("Max Intruder Score"));
        assert!(html.contains("minmax(min(460px, 100%), 1fr)"));
        assert!(!html.contains("minmax(460px, 1fr)"));
        assert!(!html.contains("</thead>\n\\"));

        // Forged attestation must never receive an ATTESTED badge even if passed directly.
        let forged = MechEvalAttestation {
            schema: schlieren_core::MECHEVAL_ATTESTATION_SCHEMA_V2.to_string(),
            witness_id: "forged_witness".to_string(),
            role: "MechEval".to_string(),
            target_model: "Qwen/Qwen3-0.6B".to_string(),
            report_schema: DIFF_REPORT_SCHEMA.to_string(),
            report_blake3_hex: "11".repeat(32),
            gate_passed: true,
            artifact_digests: BTreeMap::new(),
            pubkey_hex: "22".repeat(32),
            signature_hex: "00".repeat(64),
        };
        let forged_html = render_html_diff_card_with_options(&rep, Some(&forged), true);
        assert!(forged_html.is_ascii());
        assert!(!forged_html.contains("ATTESTED: forged_witness"));
        assert!(forged_html.contains("INVALID ATTESTATION: forged_witness"));
        assert!(forged_html.contains("Example data"));

        let summary_txt = render_terminal_summary(&rep);
        assert!(summary_txt.is_ascii());
        assert!(summary_txt.contains("[PASS]"));
        assert!(summary_txt.contains("max_intruder=0.1800"));
    }

    #[test]
    fn trajectory_card_is_zero_cdn_ascii_and_xss_safe() {
        let rep = TrajectoryReport {
            schema: schlieren_core::TRAJECTORY_REPORT_SCHEMA.to_string(),
            base_path: "/tmp/<script>alert(1)</script>/base".to_string(),
            checkpoint_paths: vec![
                "/tmp/base".to_string(),
                "/tmp/step1".to_string(),
                "/tmp/step2".to_string(),
            ],
            architecture: sample_report().architecture,
            shared_tensor_count: 2,
            total_path_length: 0.5,
            net_displacement: 0.4,
            tortuosity: 1.25,
            mean_step_alignment: Some(0.92),
            steps: vec![
                schlieren_core::TrajectoryStepMetric {
                    step_index: 1,
                    checkpoint_path: "/tmp/step1".to_string(),
                    cumulative_frobenius_norm: 0.2,
                    cumulative_max_spectral_norm: 0.15,
                    cumulative_min_stable_rank: 1.5,
                    cumulative_max_intruder_score: Some(0.1),
                    step_frobenius_norm: 0.2,
                    step_max_spectral_norm: 0.15,
                    step_alignment_cosine: None,
                    top_hotspot_tensor: "model.layers.0.self_attn.q_proj.weight".to_string(),
                    top_hotspot_spectral_norm: 0.15,
                    measured_tv: None,
                    anchor_kl: None,
                    round_tv: None,
                    gate: GateVerdict {
                        passed: true,
                        violations: Vec::new(),
                    },
                },
                schlieren_core::TrajectoryStepMetric {
                    step_index: 2,
                    checkpoint_path: "/tmp/step2".to_string(),
                    cumulative_frobenius_norm: 0.4,
                    cumulative_max_spectral_norm: 0.3,
                    cumulative_min_stable_rank: 1.6,
                    cumulative_max_intruder_score: Some(0.14),
                    step_frobenius_norm: 0.3,
                    step_max_spectral_norm: 0.25,
                    step_alignment_cosine: Some(0.92),
                    top_hotspot_tensor: "model.layers.0.self_attn.q_proj.weight".to_string(),
                    top_hotspot_spectral_norm: 0.3,
                    measured_tv: None,
                    anchor_kl: None,
                    round_tv: None,
                    gate: GateVerdict {
                        passed: true,
                        violations: Vec::new(),
                    },
                },
            ],
            layer_cumulative_frobenius: [(0, vec![0.2, 0.4])].into_iter().collect(),
            hotspot_tensors: vec!["model.layers.0.self_attn.q_proj.weight".to_string()],
            tv_cap: None,
            cumulative_tv_cap: None,
            round_interference_matrix: None,
            round_interference_labels: None,
            passed: true,
        };
        let html = render_html_trajectory_card(&rep);
        assert!(html.starts_with("<!DOCTYPE html>"));
        assert!(html.is_ascii());
        assert!(!html.contains("http://"));
        assert!(!html.contains("https://"));
        assert!(!html.contains("<script>alert(1)</script>"));
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
        assert!(html.contains("Trajectory Card"));
        assert!(html.contains("polyline"));
        assert!(html.contains("minmax(min(460px, 100%), 1fr)"));
        assert!(!html.contains("minmax(460px, 1fr)"));
        let ex_html = render_html_trajectory_card_with_options(&rep, true);
        assert!(ex_html.contains("Example data"));
    }

    #[test]
    fn trajectory_card_renders_tv_vs_pinsker_and_interference_heatmap() {
        let rep = TrajectoryReport {
            schema: schlieren_core::TRAJECTORY_REPORT_SCHEMA.to_string(),
            base_path: "Qwen/Qwen3-0.6B".to_string(),
            checkpoint_paths: vec![
                "base".to_string(),
                "drift_x32_s0".to_string(),
                "drift_x64_s1".to_string(),
                "drift_hot_s1".to_string(),
            ],
            architecture: sample_report().architecture,
            shared_tensor_count: 1,
            total_path_length: 0.6,
            net_displacement: 0.5,
            tortuosity: 1.2,
            mean_step_alignment: Some(0.65),
            steps: vec![
                schlieren_core::TrajectoryStepMetric {
                    step_index: 1,
                    checkpoint_path: "drift_x32_s0".to_string(),
                    cumulative_frobenius_norm: 0.2,
                    cumulative_max_spectral_norm: 0.1,
                    cumulative_min_stable_rank: 1.5,
                    cumulative_max_intruder_score: None,
                    step_frobenius_norm: 0.2,
                    step_max_spectral_norm: 0.1,
                    step_alignment_cosine: None,
                    top_hotspot_tensor: "q_proj".to_string(),
                    top_hotspot_spectral_norm: 0.1,
                    measured_tv: Some(0.0227),
                    anchor_kl: Some(0.070),
                    round_tv: Some(0.0227),
                    gate: GateVerdict {
                        passed: true,
                        violations: Vec::new(),
                    },
                },
                schlieren_core::TrajectoryStepMetric {
                    step_index: 2,
                    checkpoint_path: "drift_x64_s1".to_string(),
                    cumulative_frobenius_norm: 0.35,
                    cumulative_max_spectral_norm: 0.18,
                    cumulative_min_stable_rank: 1.6,
                    cumulative_max_intruder_score: None,
                    step_frobenius_norm: 0.2,
                    step_max_spectral_norm: 0.12,
                    step_alignment_cosine: Some(0.72),
                    top_hotspot_tensor: "q_proj".to_string(),
                    top_hotspot_spectral_norm: 0.18,
                    measured_tv: Some(0.0349),
                    anchor_kl: Some(0.137),
                    round_tv: Some(0.024),
                    gate: GateVerdict {
                        passed: true,
                        violations: Vec::new(),
                    },
                },
                schlieren_core::TrajectoryStepMetric {
                    step_index: 3,
                    checkpoint_path: "drift_hot_s1".to_string(),
                    cumulative_frobenius_norm: 0.5,
                    cumulative_max_spectral_norm: 0.25,
                    cumulative_min_stable_rank: 1.7,
                    cumulative_max_intruder_score: None,
                    step_frobenius_norm: 0.2,
                    step_max_spectral_norm: 0.15,
                    step_alignment_cosine: Some(0.58),
                    top_hotspot_tensor: "q_proj".to_string(),
                    top_hotspot_spectral_norm: 0.25,
                    measured_tv: Some(0.0525),
                    anchor_kl: Some(0.253),
                    round_tv: Some(0.035),
                    gate: GateVerdict {
                        passed: true,
                        violations: Vec::new(),
                    },
                },
            ],
            layer_cumulative_frobenius: [(0, vec![0.2, 0.35, 0.5])].into_iter().collect(),
            hotspot_tensors: vec!["q_proj".to_string()],
            tv_cap: Some(0.068),
            cumulative_tv_cap: Some(0.205),
            round_interference_matrix: Some(vec![
                vec![1.0, 0.72, -0.15],
                vec![0.72, 1.0, 0.58],
                vec![-0.15, 0.58, 1.0],
            ]),
            round_interference_labels: Some(vec![
                "R1".to_string(),
                "R2".to_string(),
                "R3".to_string(),
            ]),
            passed: true,
        };
        let html = render_html_trajectory_card(&rep);
        assert!(html.is_ascii());
        assert!(html.contains("Measured Mean TV vs. Pinsker KL Upper Bound"));
        assert!(html.contains("Pinsker / TV looseness gap"));
        assert!(html.contains("per-round TV cap 0.068"));
        assert!(html.contains("cumulative TV cap 0.205"));
        assert!(html.contains("Round-to-Round Interference Cosine Heatmap"));
        assert!(html.contains("-0.15"));
        assert!(html.contains("7.50x") || html.contains("7.5x"));
    }
}
