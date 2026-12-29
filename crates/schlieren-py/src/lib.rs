use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use pyo3::exceptions::{PyFileNotFoundError, PyValueError};
use pyo3::prelude::*;
use schlieren_core::{
    DURER_MECH_EVAL_SCHEMA, DiffConfig, DiffReport, DurerMechEvalAttestation, DurerTimescale,
    InterferenceConfig, InterferenceReport, MechEvalAttestation, MechanisticAuditReport,
    SchlierenError, TrajectoryReport, all_arch_presets, analyze_lora_interference,
    analyze_trajectory, attach_mechanistic_audit, blake3_hex, detect_architecture,
    diff_checkpoints, generate_ed25519_signing_key, inspect_artifact, parse_signing_key_hex,
    sign_durer_mech_eval_attestation, sign_durer_mecheval_witness, sign_mecheval_attestation,
    verify_durer_mech_eval_attestation, verify_lora_merge, verify_mecheval_attestation,
};
use schlieren_report::{
    render_html_diff_card_with_options, render_html_interference_card_with_options,
    render_html_trajectory_card_with_options, render_json_interference, render_json_report,
    render_json_trajectory, render_terminal_summary,
};

fn map_err(err: SchlierenError) -> PyErr {
    match err {
        SchlierenError::NotFound(msg) => PyFileNotFoundError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    }
}

#[pyfunction]
#[pyo3(
    name = "diff_checkpoints_json",
    signature = (base_path, cand_path, top_k=3, max_spectral_norm=None, max_top1_energy_ratio=None, min_stable_rank=None)
)]
fn py_diff_checkpoints_json(
    base_path: &str,
    cand_path: &str,
    top_k: usize,
    max_spectral_norm: Option<f64>,
    max_top1_energy_ratio: Option<f64>,
    min_stable_rank: Option<f64>,
) -> PyResult<String> {
    let cfg = DiffConfig {
        top_k,
        max_spectral_norm,
        max_top1_energy_ratio,
        min_stable_rank,
    };
    let rep =
        diff_checkpoints(Path::new(base_path), Path::new(cand_path), &cfg).map_err(map_err)?;
    render_json_report(&rep).map_err(map_err)
}

#[pyfunction]
#[pyo3(
    name = "inspect_artifact_json",
    signature = (path, top_k=3, max_spectral_norm=None, max_top1_energy_ratio=None, min_stable_rank=None)
)]
fn py_inspect_artifact_json(
    path: &str,
    top_k: usize,
    max_spectral_norm: Option<f64>,
    max_top1_energy_ratio: Option<f64>,
    min_stable_rank: Option<f64>,
) -> PyResult<String> {
    let cfg = DiffConfig {
        top_k,
        max_spectral_norm,
        max_top1_energy_ratio,
        min_stable_rank,
    };
    let rep = inspect_artifact(Path::new(path), &cfg).map_err(map_err)?;
    render_json_report(&rep).map_err(map_err)
}

#[pyfunction]
#[pyo3(name = "render_html_diff_card", signature = (report_json, attestation_json=None, example_banner=false))]
fn py_render_html_diff_card(
    report_json: &str,
    attestation_json: Option<&str>,
    example_banner: bool,
) -> PyResult<String> {
    let report: DiffReport =
        serde_json::from_str(report_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let att: Option<MechEvalAttestation> = match attestation_json {
        Some(raw) => {
            let val: serde_json::Value =
                serde_json::from_str(raw).map_err(|e| PyValueError::new_err(e.to_string()))?;
            let schema = val
                .get("schema")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            if schema == DURER_MECH_EVAL_SCHEMA {
                let datt: DurerMechEvalAttestation =
                    serde_json::from_str(raw).map_err(|e| PyValueError::new_err(e.to_string()))?;
                verify_durer_mech_eval_attestation(&datt, None).map_err(map_err)?;
                let actual = blake3_hex(report_json.as_bytes());
                if actual != datt.artifact_digest_hex {
                    return Err(PyValueError::new_err(format!(
                        "report BLAKE3 mismatch: expected {}, got {actual}",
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
            } else {
                let matt: MechEvalAttestation =
                    serde_json::from_str(raw).map_err(|e| PyValueError::new_err(e.to_string()))?;
                verify_mecheval_attestation(report_json.as_bytes(), &matt, None)
                    .map_err(map_err)?;
                Some(matt)
            }
        }
        None => None,
    };
    Ok(render_html_diff_card_with_options(
        &report,
        att.as_ref(),
        example_banner,
    ))
}

#[pyfunction]
#[pyo3(name = "generate_keypair_hex")]
fn py_generate_keypair_hex() -> PyResult<(String, String)> {
    let sk = generate_ed25519_signing_key().map_err(map_err)?;
    let sk_hex = hex::encode(sk.to_bytes());
    let pk_hex = hex::encode(sk.verifying_key().to_bytes());
    Ok((sk_hex, pk_hex))
}

#[pyfunction]
#[pyo3(
    name = "sign_mecheval_attestation_json",
    signature = (report_json, sk_hex, witness_id="schlieren_mecheval_1", target_model=None)
)]
fn py_sign_mecheval_attestation_json(
    report_json: &str,
    sk_hex: &str,
    witness_id: &str,
    target_model: Option<&str>,
) -> PyResult<String> {
    let report: DiffReport =
        serde_json::from_str(report_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let sk = parse_signing_key_hex(sk_hex).map_err(map_err)?;
    let model = target_model.unwrap_or(&report.architecture.model_id);
    let att = sign_mecheval_attestation(
        report_json.as_bytes(),
        &report.schema,
        report.gate.passed,
        model,
        witness_id,
        BTreeMap::new(),
        &sk,
    );
    serde_json::to_string_pretty(&att).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(
    name = "verify_mecheval_attestation_json",
    signature = (report_json, attestation_json, expected_pubkey_hex=None)
)]
fn py_verify_mecheval_attestation_json(
    report_json: &str,
    attestation_json: &str,
    expected_pubkey_hex: Option<&str>,
) -> PyResult<bool> {
    let att: MechEvalAttestation =
        serde_json::from_str(attestation_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    verify_mecheval_attestation(report_json.as_bytes(), &att, expected_pubkey_hex)
        .map_err(map_err)?;
    Ok(true)
}

#[pyfunction]
#[pyo3(name = "sign_durer_mecheval_witness_json")]
fn py_sign_durer_mecheval_witness_json(
    witness_id: &str,
    sk_hex: &str,
    timescale: &str,
    target_model: &str,
    base_weight_version: u64,
    artifact_digest_hex: &str,
) -> PyResult<String> {
    let sk = parse_signing_key_hex(sk_hex).map_err(map_err)?;
    let ts = DurerTimescale::parse(timescale).map_err(map_err)?;
    let wit = sign_durer_mecheval_witness(
        witness_id,
        &sk,
        ts,
        target_model,
        base_weight_version,
        artifact_digest_hex,
    )
    .map_err(map_err)?;
    serde_json::to_string_pretty(&wit).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "list_arch_presets_json")]
fn py_list_arch_presets_json() -> PyResult<String> {
    serde_json::to_string_pretty(&all_arch_presets())
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "detect_architecture_json")]
fn py_detect_architecture_json(config_json: &str) -> PyResult<String> {
    let val: serde_json::Value =
        serde_json::from_str(config_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let prof = detect_architecture(Some(&val), &BTreeMap::new());
    serde_json::to_string_pretty(&prof).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(name = "merge_mechanistic_audit_json")]
fn py_merge_mechanistic_audit_json(report_json: &str, mechanistic_json: &str) -> PyResult<String> {
    let mut report: DiffReport =
        serde_json::from_str(report_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mech: MechanisticAuditReport =
        serde_json::from_str(mechanistic_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    attach_mechanistic_audit(&mut report, mech);
    render_json_report(&report).map_err(map_err)
}

#[pyfunction]
#[pyo3(name = "blake3_hex")]
fn py_blake3_hex(data: &[u8]) -> String {
    blake3_hex(data)
}

#[pyfunction]
#[pyo3(
    name = "analyze_trajectory_json",
    signature = (checkpoints, top_k=3, max_spectral_norm=None, max_top1_energy_ratio=None, min_stable_rank=None)
)]
fn py_analyze_trajectory_json(
    checkpoints: Vec<String>,
    top_k: usize,
    max_spectral_norm: Option<f64>,
    max_top1_energy_ratio: Option<f64>,
    min_stable_rank: Option<f64>,
) -> PyResult<String> {
    let cfg = DiffConfig {
        top_k,
        max_spectral_norm,
        max_top1_energy_ratio,
        min_stable_rank,
    };
    let paths: Vec<PathBuf> = checkpoints.into_iter().map(PathBuf::from).collect();
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let rep = analyze_trajectory(&refs, &cfg).map_err(map_err)?;
    render_json_trajectory(&rep).map_err(map_err)
}

#[pyfunction]
#[pyo3(name = "render_html_trajectory_card", signature = (trajectory_json, example_banner=false))]
fn py_render_html_trajectory_card(
    trajectory_json: &str,
    example_banner: bool,
) -> PyResult<String> {
    let rep: TrajectoryReport =
        serde_json::from_str(trajectory_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(render_html_trajectory_card_with_options(
        &rep,
        example_banner,
    ))
}

#[pyfunction]
#[pyo3(
    name = "verify_lora_merge_json",
    signature = (base_path, adapter_path, merged_path, tolerance=1e-3)
)]
fn py_verify_lora_merge_json(
    base_path: &str,
    adapter_path: &str,
    merged_path: &str,
    tolerance: f64,
) -> PyResult<String> {
    let rep = verify_lora_merge(
        Path::new(base_path),
        Path::new(adapter_path),
        Path::new(merged_path),
        tolerance,
    )
    .map_err(map_err)?;
    serde_json::to_string_pretty(&rep).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(
    name = "analyze_lora_interference_json",
    signature = (adapters, min_round_cosine=None, max_undone_share=None)
)]
fn py_analyze_lora_interference_json(
    adapters: Vec<String>,
    min_round_cosine: Option<f64>,
    max_undone_share: Option<f64>,
) -> PyResult<String> {
    let cfg = InterferenceConfig {
        min_round_cosine,
        max_undone_share,
    };
    let paths: Vec<PathBuf> = adapters.into_iter().map(PathBuf::from).collect();
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let rep = analyze_lora_interference(&refs, &cfg).map_err(map_err)?;
    render_json_interference(&rep).map_err(map_err)
}

#[pyfunction]
#[pyo3(name = "render_html_interference_card", signature = (interference_json, example_banner=false))]
fn py_render_html_interference_card(
    interference_json: &str,
    example_banner: bool,
) -> PyResult<String> {
    let rep: InterferenceReport = serde_json::from_str(interference_json)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(render_html_interference_card_with_options(
        &rep,
        example_banner,
    ))
}

#[pyfunction]
#[pyo3(
    name = "sign_durer_mech_eval_attestation_json",
    signature = (sk_hex, verifier_id, base_model_id, artifact_digest_hex, igs_value, cpr, max_genuine_delta_norm, sneaky_exploits, overall_pass)
)]
#[allow(clippy::too_many_arguments)]
fn py_sign_durer_mech_eval_attestation_json(
    sk_hex: &str,
    verifier_id: &str,
    base_model_id: &str,
    artifact_digest_hex: &str,
    igs_value: f64,
    cpr: f64,
    max_genuine_delta_norm: f64,
    sneaky_exploits: usize,
    overall_pass: bool,
) -> PyResult<String> {
    let sk = parse_signing_key_hex(sk_hex).map_err(map_err)?;
    let att = sign_durer_mech_eval_attestation(
        &sk,
        verifier_id,
        base_model_id,
        artifact_digest_hex,
        igs_value,
        cpr,
        max_genuine_delta_norm,
        sneaky_exploits,
        overall_pass,
    )
    .map_err(map_err)?;
    serde_json::to_string_pretty(&att).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(
    name = "verify_durer_mech_eval_attestation_json",
    signature = (attestation_json, expected_pubkey_hex=None)
)]
fn py_verify_durer_mech_eval_attestation_json(
    attestation_json: &str,
    expected_pubkey_hex: Option<&str>,
) -> PyResult<bool> {
    let att: DurerMechEvalAttestation =
        serde_json::from_str(attestation_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    verify_durer_mech_eval_attestation(&att, expected_pubkey_hex).map_err(map_err)?;
    Ok(true)
}

#[pyfunction]
#[pyo3(name = "render_terminal_summary")]
fn py_render_terminal_summary(report_json: &str) -> PyResult<String> {
    let report: DiffReport =
        serde_json::from_str(report_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(render_terminal_summary(&report))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_diff_checkpoints_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_inspect_artifact_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_render_html_diff_card, m)?)?;
    m.add_function(wrap_pyfunction!(py_generate_keypair_hex, m)?)?;
    m.add_function(wrap_pyfunction!(py_sign_mecheval_attestation_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_verify_mecheval_attestation_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_sign_durer_mecheval_witness_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_list_arch_presets_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_detect_architecture_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_merge_mechanistic_audit_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_blake3_hex, m)?)?;
    m.add_function(wrap_pyfunction!(py_analyze_trajectory_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_render_html_trajectory_card, m)?)?;
    m.add_function(wrap_pyfunction!(py_verify_lora_merge_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_analyze_lora_interference_json, m)?)?;
    m.add_function(wrap_pyfunction!(py_render_html_interference_card, m)?)?;
    m.add_function(wrap_pyfunction!(
        py_sign_durer_mech_eval_attestation_json,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        py_verify_durer_mech_eval_attestation_json,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(py_render_terminal_summary, m)?)?;
    Ok(())
}
