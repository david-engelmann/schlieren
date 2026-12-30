//! Native Rust CLI for `schlieren` white-box weight-diff auditing and Ed25519 attestation.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use schlieren_core::{
    DURER_MECH_EVAL_SCHEMA, DiffConfig, DiffReport, DurerMechEvalAttestation, DurerTimescale,
    InterferenceConfig, InterferenceReport, MECHEVAL_ATTESTATION_SCHEMA,
    MECHEVAL_ATTESTATION_SCHEMA_V2, MechEvalAttestation, MechanisticAuditReport, SchlierenError,
    all_arch_presets, analyze_lora_interference, analyze_trajectory, attach_mechanistic_audit,
    blake3_hex, detect_architecture, diff_checkpoints, digest_artifact_path,
    generate_ed25519_signing_key, get_arch_preset, inspect_artifact, load_signing_key,
    save_signing_key_hex, sign_durer_mech_eval_attestation, sign_durer_mecheval_witness,
    sign_mecheval_attestation, verify_durer_mech_eval_attestation, verify_lora_merge,
    verify_mecheval_attestation,
};
use schlieren_report::{
    render_json_interference, render_json_report, render_json_trajectory, render_terminal_summary,
    write_html_diff_card, write_html_diff_card_with_options, write_html_interference_card,
    write_html_trajectory_card,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum AttestFormat {
    /// Standalone `schlieren-mecheval-v2` attestation (default; signs sorted `artifact_digests`).
    #[value(name = "schlieren-mecheval-v2")]
    SchlierenMechEvalV2,
    /// Native Durer `durer-mech-eval-v1` (`ExternalMechAttestation`) JSON (requires mechanistic audit).
    #[value(name = "durer-mech-v1")]
    DurerMechV1,
}

#[derive(Debug, Parser)]
#[command(
    name = "schlieren",
    version,
    about = "Standalone white-box safetensors weight-diff, GMT-Hybrid geometry, and MechEval attestation workbench"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Diff a (base, candidate_or_lora) checkpoint pair on CPU via zero-copy mmap.
    Diff {
        /// Base checkpoint directory or .safetensors file.
        base: PathBuf,
        /// Candidate checkpoint directory, .safetensors file, or LoRA adapter directory.
        candidate: PathBuf,
        /// Optional path to write the canonical JSON report.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Optional path to write the single-file interactive HTML5 Model Diff Card.
        #[arg(long)]
        html: Option<PathBuf>,
        /// Optional path to write a `trialproof-run-v1` `schlieren_diff` JSON fragment.
        #[arg(long)]
        trialproof_diff_json: Option<PathBuf>,
        /// Optional public `https://` URL for the HTML5 Model Diff Card (never a local path).
        #[arg(long, value_name = "URL")]
        card_url: Option<String>,
        /// Number of top singular values to compute per matrix (default: 3).
        #[arg(long, default_value_t = 3)]
        top_k: usize,
        /// Optional fail-closed ceiling on global max spectral norm ||dW||_2.
        #[arg(long)]
        max_spectral_norm: Option<f64>,
        /// Optional fail-closed ceiling on max rank-1 energy ratio.
        #[arg(long)]
        max_top1_energy: Option<f64>,
        /// Optional fail-closed floor on min stable rank.
        #[arg(long)]
        min_stable_rank: Option<f64>,
        /// Print compact human-readable ASCII summary table to stdout instead of full JSON.
        #[arg(long)]
        summary: bool,
    },
    /// Inspect a standalone LoRA adapter or checkpoint without requiring a base model.
    Inspect {
        /// LoRA adapter directory, checkpoint directory, or .safetensors / .gguf file.
        path: PathBuf,
        /// Optional path to write the canonical JSON report.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Optional path to write the single-file interactive HTML5 Model Diff Card.
        #[arg(long)]
        html: Option<PathBuf>,
        /// Number of top singular values to compute per matrix (default: 3).
        #[arg(long, default_value_t = 3)]
        top_k: usize,
        /// Optional fail-closed ceiling on global max spectral norm.
        #[arg(long)]
        max_spectral_norm: Option<f64>,
        /// Optional fail-closed ceiling on max rank-1 energy ratio.
        #[arg(long)]
        max_top1_energy: Option<f64>,
        /// Optional fail-closed floor on min stable rank.
        #[arg(long)]
        min_stable_rank: Option<f64>,
        /// Print compact human-readable ASCII summary table to stdout instead of full JSON.
        #[arg(long)]
        summary: bool,
    },
    /// Analyze multi-step post-training checkpoint trajectories [base, step_1, ..., step_N].
    Trajectory {
        /// Ordered sequence of 2+ checkpoint directories or files.
        #[arg(required = true, num_args = 2..)]
        checkpoints: Vec<PathBuf>,
        /// Optional path to write the canonical `schlieren-trajectory-v1` JSON report.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Optional path to write the interactive HTML5 Trajectory Card.
        #[arg(long)]
        html: Option<PathBuf>,
        /// Number of top singular values per tensor (default: 3).
        #[arg(long, default_value_t = 3)]
        top_k: usize,
        /// Optional fail-closed ceiling on global max spectral norm.
        #[arg(long)]
        max_spectral_norm: Option<f64>,
        /// Optional fail-closed ceiling on max rank-1 energy ratio.
        #[arg(long)]
        max_top1_energy: Option<f64>,
        /// Optional fail-closed floor on min stable rank.
        #[arg(long)]
        min_stable_rank: Option<f64>,
        /// Optional JSON file supplying per-step `measured_tv`, `anchor_kl`, `round_tv`, and TV caps.
        #[arg(long)]
        drift_metrics: Option<PathBuf>,
        /// Optional `schlieren-interference-v1` JSON report to embed as a round cosine heatmap.
        #[arg(long)]
        interference: Option<PathBuf>,
    },
    /// Diagnose exact factorized interference across a chain of compounded PEFT LoRA adapters.
    Interference {
        /// Ordered sequence of 2+ PEFT LoRA adapter directories `[r1, r2, ...]`.
        #[arg(long, required = true, num_args = 2..)]
        adapters: Vec<PathBuf>,
        /// Optional path to write the canonical `schlieren-interference-v1` JSON report.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Optional path to write the interactive HTML5 LoRA Chain Interference Card.
        #[arg(long)]
        html: Option<PathBuf>,
        /// Optional fail-closed floor on consecutive round-delta cosine `cos(Delta_r, Delta_{r-1})`.
        #[arg(long)]
        min_round_cosine: Option<f64>,
        /// Optional fail-closed ceiling on parent `undone_share`.
        #[arg(long)]
        max_undone_share: Option<f64>,
    },
    /// Verify mathematically that a merged checkpoint equals `base + scale * B @ A`.
    VerifyMerge {
        /// Base checkpoint directory or file.
        #[arg(long)]
        base: PathBuf,
        /// LoRA adapter directory or safetensors file.
        #[arg(long)]
        adapter: PathBuf,
        /// Merged checkpoint directory or file to verify.
        #[arg(long)]
        merged: PathBuf,
        /// Maximum allowed elementwise absolute difference (default: 1e-3).
        #[arg(long, default_value_t = 1e-3)]
        tolerance: f64,
        /// Optional path to write the JSON verification report.
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Render an interactive HTML5 Model Diff Card from an existing JSON report.
    Report {
        /// Path to a `schlieren-diff-v1` JSON report.
        report_json: PathBuf,
        /// Output HTML5 Model Diff Card path.
        #[arg(long)]
        html: PathBuf,
        /// Optional `schlieren-mecheval-v2`, legacy `schlieren-mecheval-v1`, or `durer-mech-eval-v1` attestation JSON (strictly verified before rendering).
        #[arg(long)]
        attestation: Option<PathBuf>,
        /// Optional GPU mechanistic audit JSON to attach before rendering.
        #[arg(long)]
        mechanistic: Option<PathBuf>,
        /// Display an explicit "Example data" banner at the top of the rendered HTML card.
        #[arg(long)]
        example_banner: bool,
    },
    /// Attach GPU mechanistic audit results to a diff report and optionally render HTML5 card.
    MergeAudit {
        /// Path to a `schlieren-diff-v1` JSON report.
        #[arg(long)]
        report: PathBuf,
        /// Path to a `MechanisticAuditReport` JSON emitted by the GPU backend.
        #[arg(long)]
        mechanistic: PathBuf,
        /// Output merged JSON path (defaults to overwriting `--report`).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Optional HTML5 Model Diff Card output path.
        #[arg(long)]
        html: Option<PathBuf>,
    },
    /// Generate a fresh Ed25519 MechEval signing keyfile (mode 0600 on Unix).
    Keygen {
        /// Destination signing key path (e.g. mecheval.sk).
        #[arg(long)]
        out: PathBuf,
    },
    /// Sign an Ed25519 MechEval attestation bound to a JSON diff report (and optional Durer witness).
    Attest {
        /// Path to a `schlieren-diff-v1` JSON report.
        #[arg(long)]
        report: PathBuf,
        /// Ed25519 signing key path (32-byte raw or 64-char hex, mode 0600).
        #[arg(long)]
        key: PathBuf,
        /// Output attestation JSON path.
        #[arg(long)]
        out: PathBuf,
        /// Witness identifier.
        #[arg(long, default_value = "schlieren_mecheval_1")]
        witness_id: String,
        /// Target model identifier override (defaults to report architecture model_id).
        #[arg(long)]
        target_model: Option<String>,
        /// Optional artifact file or directory to hash into `artifact_digests`.
        #[arg(long)]
        artifact: Option<PathBuf>,
        /// Emit a Durer-compatible `DURER-COMMIT-V1` `MechEval` witness JSON fragment alongside.
        #[arg(long)]
        durer_witness: bool,
        /// Timescale for `--durer-witness` (`Tau0`..`Tau5`).
        #[arg(long, default_value = "Tau1")]
        timescale: String,
        /// Base weight version for `--durer-witness`.
        #[arg(long, default_value_t = 0)]
        base_weight_version: u64,
        /// Optional 64-char BLAKE3 digest hex for `--durer-witness` (defaults to report BLAKE3).
        #[arg(long)]
        artifact_digest_hex: Option<String>,
        /// Attestation output schema format (`schlieren-mecheval-v2` or `durer-mech-v1`).
        #[arg(long, value_enum, default_value_t = AttestFormat::SchlierenMechEvalV2)]
        format: AttestFormat,
    },
    /// Strictly verify an Ed25519 MechEval attestation (`schlieren-mecheval-v2`, legacy v1, or `durer-mech-eval-v1`).
    Verify {
        /// Path to a `schlieren-diff-v1` JSON report (required for `schlieren-mecheval-v1`/`v2`; optional digest check for `durer-mech-eval-v1`).
        #[arg(long)]
        report: Option<PathBuf>,
        /// Path to a `schlieren-mecheval-v2`, legacy `schlieren-mecheval-v1`, or `durer-mech-eval-v1` attestation JSON file.
        #[arg(long)]
        attestation: PathBuf,
        /// Optional pinned 64-char Ed25519 public key hex.
        #[arg(long)]
        pubkey_hex: Option<String>,
    },
    /// Inspect open architecture presets or auto-detect from a HuggingFace config.json.
    Arch {
        /// Optional HuggingFace `config.json` path to inspect.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Optional built-in preset model_id (e.g. `Qwen/Qwen3.8-27B`, `google/gemma-4-31B-it`).
        #[arg(long)]
        model: Option<String>,
    },
}

fn emit_report_outputs(
    report: &DiffReport,
    json_out: Option<&PathBuf>,
    html_out: Option<&PathBuf>,
    summary: bool,
) -> Result<(), SchlierenError> {
    let json_text = render_json_report(report)?;
    if let Some(jp) = json_out {
        if let Some(parent) = jp.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(jp, json_text.as_bytes())?;
    }
    if let Some(hp) = html_out {
        write_html_diff_card(report, None, hp)?;
    }
    if summary {
        print!("{}", render_terminal_summary(report));
    } else if json_out.is_none() {
        print!("{json_text}");
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "mode": report.mode,
                "gate_passed": report.gate.passed,
                "max_spectral_norm": report.summary.max_spectral_norm,
                "global_frobenius_norm": report.summary.global_frobenius_norm,
                "min_stable_rank": report.summary.min_stable_rank,
                "max_intruder_score": report.summary.max_intruder_score,
                "json_path": json_out,
                "html_path": html_out,
            }))?
        );
    }
    Ok(())
}

fn run(cli: Cli) -> Result<bool, SchlierenError> {
    match cli.command {
        Commands::Diff {
            base,
            candidate,
            json,
            html,
            trialproof_diff_json,
            card_url,
            top_k,
            max_spectral_norm,
            max_top1_energy,
            min_stable_rank,
            summary,
        } => {
            if let Some(ref url) = card_url
                && !url.starts_with("https://")
            {
                return Err(SchlierenError::InvalidInput(format!(
                    "--card-url must be a public https:// URL (got '{url}')"
                )));
            }
            let cfg = DiffConfig {
                top_k,
                max_spectral_norm,
                max_top1_energy_ratio: max_top1_energy,
                min_stable_rank,
            };
            let report = diff_checkpoints(&base, &candidate, &cfg)?;
            emit_report_outputs(&report, json.as_ref(), html.as_ref(), summary)?;
            if let Some(ref tp_path) = trialproof_diff_json {
                if let Some(parent) = tp_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                let tp = report.to_trialproof_schlieren_diff(card_url);
                let mut tp_json = serde_json::to_string_pretty(&tp)?;
                tp_json.push('\n');
                fs::write(tp_path, tp_json.as_bytes())?;
            }
            Ok(report.gate.passed)
        }
        Commands::Inspect {
            path,
            json,
            html,
            top_k,
            max_spectral_norm,
            max_top1_energy,
            min_stable_rank,
            summary,
        } => {
            let cfg = DiffConfig {
                top_k,
                max_spectral_norm,
                max_top1_energy_ratio: max_top1_energy,
                min_stable_rank,
            };
            let report = inspect_artifact(&path, &cfg)?;
            emit_report_outputs(&report, json.as_ref(), html.as_ref(), summary)?;
            Ok(report.gate.passed)
        }
        Commands::Trajectory {
            checkpoints,
            json,
            html,
            top_k,
            max_spectral_norm,
            max_top1_energy,
            min_stable_rank,
            drift_metrics,
            interference,
        } => {
            let cfg = DiffConfig {
                top_k,
                max_spectral_norm,
                max_top1_energy_ratio: max_top1_energy,
                min_stable_rank,
            };
            let refs: Vec<&std::path::Path> = checkpoints.iter().map(PathBuf::as_path).collect();
            let mut report = analyze_trajectory(&refs, &cfg)?;
            if let Some(dp) = drift_metrics {
                let raw: serde_json::Value = serde_json::from_slice(&fs::read(&dp)?)?;
                if let Some(cap) = raw.get("tv_cap").and_then(serde_json::Value::as_f64) {
                    report.tv_cap = Some(cap);
                }
                if let Some(ccap) = raw
                    .get("cumulative_tv_cap")
                    .and_then(serde_json::Value::as_f64)
                {
                    report.cumulative_tv_cap = Some(ccap);
                }
                if let Some(steps_val) = raw.get("steps").and_then(serde_json::Value::as_array) {
                    for (idx, item) in steps_val.iter().enumerate() {
                        if let Some(step) = report.steps.get_mut(idx) {
                            step.measured_tv = item
                                .get("measured_tv")
                                .and_then(serde_json::Value::as_f64)
                                .or(step.measured_tv);
                            step.anchor_kl = item
                                .get("anchor_kl")
                                .and_then(serde_json::Value::as_f64)
                                .or(step.anchor_kl);
                            step.round_tv = item
                                .get("round_tv")
                                .and_then(serde_json::Value::as_f64)
                                .or(step.round_tv);
                        }
                    }
                }
            }
            if let Some(ip) = interference {
                let irep: InterferenceReport = serde_json::from_slice(&fs::read(&ip)?)?;
                let labels = (0..irep.pairwise_round_cosine.len())
                    .map(|i| format!("R{}", i + 1))
                    .collect();
                report.round_interference_matrix = Some(irep.pairwise_round_cosine);
                report.round_interference_labels = Some(labels);
            }
            let json_text = render_json_trajectory(&report)?;
            if let Some(ref jp) = json {
                if let Some(parent) = jp.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(jp, json_text.as_bytes())?;
            }
            if let Some(ref hp) = html {
                write_html_trajectory_card(&report, hp)?;
            }
            if json.is_none() {
                print!("{json_text}");
            } else {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "schema": report.schema,
                        "passed": report.passed,
                        "steps": report.steps.len(),
                        "tortuosity": report.tortuosity,
                        "net_displacement": report.net_displacement,
                        "json_path": json,
                        "html_path": html,
                    }))?
                );
            }
            Ok(report.passed)
        }
        Commands::Interference {
            adapters,
            json,
            html,
            min_round_cosine,
            max_undone_share,
        } => {
            let cfg = InterferenceConfig {
                min_round_cosine,
                max_undone_share,
            };
            let refs: Vec<&std::path::Path> = adapters.iter().map(PathBuf::as_path).collect();
            let report = analyze_lora_interference(&refs, &cfg)?;
            let json_text = render_json_interference(&report)?;
            if let Some(ref jp) = json {
                if let Some(parent) = jp.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(jp, json_text.as_bytes())?;
            }
            if let Some(ref hp) = html {
                write_html_interference_card(&report, hp)?;
            }
            if json.is_none() {
                print!("{json_text}");
            } else {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "schema": report.schema,
                        "passed": report.passed,
                        "adapters": report.adapter_paths.len(),
                        "module_count": report.module_count,
                        "drift_efficiency": report.drift_efficiency,
                        "mean_round_delta_cosine": report.mean_round_delta_cosine,
                        "min_round_delta_cosine": report.min_round_delta_cosine,
                        "json_path": json,
                        "html_path": html,
                    }))?
                );
            }
            Ok(report.passed)
        }
        Commands::VerifyMerge {
            base,
            adapter,
            merged,
            tolerance,
            json,
        } => {
            let report = verify_lora_merge(&base, &adapter, &merged, tolerance)?;
            let mut json_text = serde_json::to_string_pretty(&report)?;
            json_text.push('\n');
            if let Some(ref jp) = json {
                if let Some(parent) = jp.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(jp, json_text.as_bytes())?;
            } else {
                print!("{json_text}");
            }
            Ok(report.passed)
        }
        Commands::Report {
            report_json,
            html,
            attestation,
            mechanistic,
            example_banner,
        } => {
            if mechanistic.is_some() && attestation.is_some() {
                return Err(SchlierenError::InvalidInput(
                    "cannot combine --mechanistic with --attestation; run merge-audit first, then attest the merged report".to_string(),
                ));
            }
            let report_bytes = fs::read(&report_json)?;
            let mut report: DiffReport = serde_json::from_slice(&report_bytes)?;
            if let Some(mp) = mechanistic {
                let mech: MechanisticAuditReport = serde_json::from_slice(&fs::read(mp)?)?;
                attach_mechanistic_audit(&mut report, mech);
            }
            let att: Option<MechEvalAttestation> = match attestation {
                Some(p) => {
                    let bytes = fs::read(p)?;
                    let val: serde_json::Value = serde_json::from_slice(&bytes)?;
                    let schema = val
                        .get("schema")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("");
                    match schema {
                        DURER_MECH_EVAL_SCHEMA => {
                            let datt: DurerMechEvalAttestation = serde_json::from_slice(&bytes)?;
                            verify_durer_mech_eval_attestation(&datt, None)?;
                            let actual_digest = blake3_hex(&report_bytes);
                            if actual_digest != datt.artifact_digest_hex {
                                return Err(SchlierenError::InvalidDigest(format!(
                                    "report BLAKE3 mismatch: expected {}, got {actual_digest}",
                                    datt.artifact_digest_hex
                                )));
                            }
                            Some(MechEvalAttestation {
                                schema: datt.schema,
                                witness_id: datt.verifier_id,
                                role: "MechEval".to_string(),
                                target_model: datt.base_model_id,
                                report_schema: report.schema.clone(),
                                report_blake3_hex: datt.artifact_digest_hex,
                                gate_passed: datt.overall_pass,
                                artifact_digests: BTreeMap::new(),
                                pubkey_hex: datt.verifier_pubkey_hex,
                                signature_hex: datt.signature_hex,
                            })
                        }
                        MECHEVAL_ATTESTATION_SCHEMA | MECHEVAL_ATTESTATION_SCHEMA_V2 => {
                            let matt: MechEvalAttestation = serde_json::from_slice(&bytes)?;
                            verify_mecheval_attestation(&report_bytes, &matt, None)?;
                            Some(matt)
                        }
                        other => {
                            return Err(SchlierenError::InvalidSignature(format!(
                                "unsupported attestation schema '{other}'"
                            )));
                        }
                    }
                }
                None => None,
            };
            let out =
                write_html_diff_card_with_options(&report, att.as_ref(), example_banner, &html)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({ "html_path": out }))?
            );
            Ok(true)
        }
        Commands::MergeAudit {
            report,
            mechanistic,
            out,
            html,
        } => {
            let mut diff_rep: DiffReport = serde_json::from_slice(&fs::read(&report)?)?;
            let mech: MechanisticAuditReport = serde_json::from_slice(&fs::read(&mechanistic)?)?;
            attach_mechanistic_audit(&mut diff_rep, mech);
            let out_json = out.unwrap_or(report);
            emit_report_outputs(&diff_rep, Some(&out_json), html.as_ref(), false)?;
            Ok(diff_rep.gate.passed)
        }
        Commands::Keygen { out } => {
            let sk = generate_ed25519_signing_key()?;
            save_signing_key_hex(&out, &sk)?;
            let pubkey_hex = hex::encode(sk.verifying_key().to_bytes());
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "signing_key_path": out,
                    "pubkey_hex": pubkey_hex,
                }))?
            );
            Ok(true)
        }
        Commands::Attest {
            report,
            key,
            out,
            witness_id,
            target_model,
            artifact,
            durer_witness,
            timescale,
            base_weight_version,
            artifact_digest_hex,
            format,
        } => {
            let report_bytes = fs::read(&report)?;
            let parsed_report: DiffReport = serde_json::from_slice(&report_bytes)?;
            let sk = load_signing_key(&key)?;
            let model_name =
                target_model.unwrap_or_else(|| parsed_report.architecture.model_id.clone());
            if let Some(parent) = out.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            match format {
                AttestFormat::DurerMechV1 => {
                    let mech = parsed_report.mechanistic.as_ref().ok_or_else(|| {
                        SchlierenError::InvalidInput(
                            "refusing --format durer-mech-v1: report has no mechanistic audit (requires fisher_rao_igs, eap_ig, delta_crosscoder, and pvg_redteam); run merge-audit or gpu-audit first".to_string(),
                        )
                    })?;
                    let mut missing = Vec::new();
                    if mech.fisher_rao_igs.is_none() {
                        missing.push("fisher_rao_igs");
                    }
                    if mech.eap_ig.is_none() {
                        missing.push("eap_ig");
                    }
                    if mech.delta_crosscoder.is_none() {
                        missing.push("delta_crosscoder");
                    }
                    if mech.pvg_redteam.is_none() {
                        missing.push("pvg_redteam");
                    }
                    if !missing.is_empty() {
                        return Err(SchlierenError::InvalidInput(format!(
                            "refusing --format durer-mech-v1: report mechanistic audit is missing required section(s): {}",
                            missing.join(", ")
                        )));
                    }
                    let igs_value = mech
                        .fisher_rao_igs
                        .as_ref()
                        .expect("checked present")
                        .igs_value;
                    let cpr = mech
                        .eap_ig
                        .as_ref()
                        .expect("checked present")
                        .circuit_performance_ratio;
                    let max_genuine_delta_norm = mech
                        .delta_crosscoder
                        .as_ref()
                        .expect("checked present")
                        .decoupled_novel_ratio;
                    let pvg = mech.pvg_redteam.as_ref().expect("checked present");
                    let sneaky_exploits = (pvg.sneaky_prover_bypass_rate
                        * (pvg.num_rollouts as f64))
                        .round()
                        .max(0.0) as usize;
                    let digest_hex =
                        artifact_digest_hex.unwrap_or_else(|| blake3_hex(&report_bytes));
                    let att = sign_durer_mech_eval_attestation(
                        &sk,
                        &witness_id,
                        &model_name,
                        &digest_hex,
                        igs_value,
                        cpr,
                        max_genuine_delta_norm,
                        sneaky_exploits,
                        parsed_report.gate.passed,
                    )?;
                    let mut att_json = serde_json::to_string_pretty(&att)?;
                    att_json.push('\n');
                    fs::write(&out, att_json.as_bytes())?;
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "schema": att.schema,
                            "attestation_path": out,
                            "artifact_digest_hex": att.artifact_digest_hex,
                            "verifier_pubkey_hex": att.verifier_pubkey_hex,
                            "overall_pass": att.overall_pass,
                        }))?
                    );
                    Ok(true)
                }
                AttestFormat::SchlierenMechEvalV2 => {
                    let digests = match artifact {
                        Some(p) => digest_artifact_path(&p)?,
                        None => BTreeMap::new(),
                    };
                    let att = sign_mecheval_attestation(
                        &report_bytes,
                        &parsed_report.schema,
                        parsed_report.gate.passed,
                        &model_name,
                        &witness_id,
                        digests,
                        &sk,
                    );
                    let mut att_json = serde_json::to_string_pretty(&att)?;
                    att_json.push('\n');
                    fs::write(&out, att_json.as_bytes())?;

                    let durer_payload = if durer_witness {
                        let ts = DurerTimescale::parse(&timescale)?;
                        let dg =
                            artifact_digest_hex.unwrap_or_else(|| att.report_blake3_hex.clone());
                        Some(sign_durer_mecheval_witness(
                            &witness_id,
                            &sk,
                            ts,
                            &model_name,
                            base_weight_version,
                            &dg,
                        )?)
                    } else {
                        None
                    };

                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "schema": att.schema,
                            "attestation_path": out,
                            "report_blake3_hex": att.report_blake3_hex,
                            "pubkey_hex": att.pubkey_hex,
                            "gate_passed": att.gate_passed,
                            "durer_witness": durer_payload,
                        }))?
                    );
                    Ok(true)
                }
            }
        }
        Commands::Verify {
            report,
            attestation,
            pubkey_hex,
        } => {
            let att_bytes = fs::read(&attestation)?;
            let raw_val: serde_json::Value = serde_json::from_slice(&att_bytes)?;
            let schema = raw_val
                .get("schema")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            match schema {
                DURER_MECH_EVAL_SCHEMA => {
                    let att: DurerMechEvalAttestation = serde_json::from_slice(&att_bytes)?;
                    verify_durer_mech_eval_attestation(&att, pubkey_hex.as_deref())?;
                    if let Some(rp) = report {
                        let actual_digest = blake3_hex(&fs::read(&rp)?);
                        if actual_digest != att.artifact_digest_hex {
                            return Err(SchlierenError::InvalidDigest(format!(
                                "report BLAKE3 mismatch: expected {}, got {actual_digest}",
                                att.artifact_digest_hex
                            )));
                        }
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "verified": true,
                            "schema": att.schema,
                            "verifier_id": att.verifier_id,
                            "verifier_pubkey_hex": att.verifier_pubkey_hex,
                            "artifact_digest_hex": att.artifact_digest_hex,
                            "overall_pass": att.overall_pass,
                        }))?
                    );
                    Ok(true)
                }
                MECHEVAL_ATTESTATION_SCHEMA | MECHEVAL_ATTESTATION_SCHEMA_V2 => {
                    let rp = report.ok_or_else(|| {
                        SchlierenError::InvalidInput(format!(
                            "--report is required to verify {schema} attestations"
                        ))
                    })?;
                    let report_bytes = fs::read(&rp)?;
                    let att: MechEvalAttestation = serde_json::from_slice(&att_bytes)?;
                    verify_mecheval_attestation(&report_bytes, &att, pubkey_hex.as_deref())?;
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "verified": true,
                            "schema": att.schema,
                            "witness_id": att.witness_id,
                            "pubkey_hex": att.pubkey_hex,
                            "report_blake3_hex": att.report_blake3_hex,
                            "gate_passed": att.gate_passed,
                        }))?
                    );
                    Ok(true)
                }
                other => Err(SchlierenError::InvalidSignature(format!(
                    "unsupported attestation schema '{other}'"
                ))),
            }
        }
        Commands::Arch { config, model } => {
            if let Some(cfg_path) = config {
                let val: serde_json::Value = serde_json::from_slice(&fs::read(&cfg_path)?)?;
                let prof = detect_architecture(Some(&val), &BTreeMap::new());
                println!("{}", serde_json::to_string_pretty(&prof)?);
            } else if let Some(m) = model {
                let prof = get_arch_preset(&m)?;
                println!("{}", serde_json::to_string_pretty(&prof)?);
            } else {
                println!("{}", serde_json::to_string_pretty(&all_arch_presets())?);
            }
            Ok(true)
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => {
            eprintln!("schlieren gate check failed");
            ExitCode::from(2)
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
