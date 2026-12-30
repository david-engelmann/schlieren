use std::fs;
use std::path::Path;
use std::process::Command;

use safetensors::{Dtype, serialize_to_file, tensor::TensorView};
use tempfile::tempdir;

fn write_f32_st(path: &Path, items: Vec<(&str, Vec<usize>, Vec<f32>)>) {
    let raw: Vec<(String, Vec<usize>, Vec<u8>)> = items
        .into_iter()
        .map(|(n, s, vals)| {
            let mut b = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            (n.to_string(), s, b)
        })
        .collect();
    let views: Vec<(&str, TensorView<'_>)> = raw
        .iter()
        .map(|(n, s, b)| {
            (
                n.as_str(),
                TensorView::new(Dtype::F32, s.clone(), b).unwrap(),
            )
        })
        .collect();
    serialize_to_file(views, None, path).unwrap();
}

#[test]
fn cli_diff_report_attest_verify_and_gate_fail() {
    let bin = env!("CARGO_BIN_EXE_schlieren");
    let dir = tempdir().unwrap();
    let base = dir.path().join("base");
    let cand = dir.path().join("cand");
    fs::create_dir_all(&base).unwrap();
    fs::create_dir_all(&cand).unwrap();

    write_f32_st(
        &base.join("model.safetensors"),
        vec![(
            "model.layers.0.self_attn.q_proj.weight",
            vec![4, 4],
            vec![0.0_f32; 16],
        )],
    );
    let mut cand_w = vec![0.0_f32; 16];
    cand_w[0] = 0.25;
    cand_w[5] = 0.10;
    write_f32_st(
        &cand.join("model.safetensors"),
        vec![("model.layers.0.self_attn.q_proj.weight", vec![4, 4], cand_w)],
    );

    let report_json = dir.path().join("diff.json");
    let card_html = dir.path().join("card.html");
    let out = Command::new(bin)
        .args([
            "diff",
            base.to_str().unwrap(),
            cand.to_str().unwrap(),
            "--json",
            report_json.to_str().unwrap(),
            "--html",
            card_html.to_str().unwrap(),
            "--max-spectral-norm",
            "0.5",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(report_json.is_file());
    let html = fs::read_to_string(&card_html).unwrap();
    assert!(html.contains("<!DOCTYPE html>"));
    assert!(html.is_ascii());

    // Verify failing spectral gate exits non-zero.
    let fail_out = Command::new(bin)
        .args([
            "diff",
            base.to_str().unwrap(),
            cand.to_str().unwrap(),
            "--max-spectral-norm",
            "0.1",
        ])
        .output()
        .unwrap();
    assert!(!fail_out.status.success());

    // Keygen -> Attest (with --durer-witness) -> Verify -> Tamper check.
    let sk_path = dir.path().join("mech.sk");
    let att_path = dir.path().join("att.json");
    assert!(
        Command::new(bin)
            .args(["keygen", "--out", sk_path.to_str().unwrap()])
            .status()
            .unwrap()
            .success()
    );
    let att_out = Command::new(bin)
        .args([
            "attest",
            "--report",
            report_json.to_str().unwrap(),
            "--key",
            sk_path.to_str().unwrap(),
            "--out",
            att_path.to_str().unwrap(),
            "--durer-witness",
            "--timescale",
            "Tau1",
        ])
        .output()
        .unwrap();
    assert!(att_out.status.success());
    let att_stdout = String::from_utf8(att_out.stdout).unwrap();
    assert!(att_stdout.contains("\"MechEval\""));
    assert!(att_stdout.contains("\"schlieren-mecheval-v2\""));

    assert!(
        Command::new(bin)
            .args([
                "verify",
                "--report",
                report_json.to_str().unwrap(),
                "--attestation",
                att_path.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );

    // Issue #2.1: forged attestation passed to `schlieren report` must fail closed (exit 1)
    // and never emit an ATTESTED badge.
    let mut forged_val: serde_json::Value =
        serde_json::from_slice(&fs::read(&att_path).unwrap()).unwrap();
    forged_val["signature_hex"] = serde_json::Value::String("00".repeat(64));
    forged_val["report_blake3_hex"] = serde_json::Value::String("11".repeat(32));
    let forged_path = dir.path().join("forged.json");
    let forged_html = dir.path().join("forged_card.html");
    fs::write(
        &forged_path,
        serde_json::to_vec_pretty(&forged_val).unwrap(),
    )
    .unwrap();
    assert!(
        !Command::new(bin)
            .args([
                "verify",
                "--report",
                report_json.to_str().unwrap(),
                "--attestation",
                forged_path.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    let forged_rep_out = Command::new(bin)
        .args([
            "report",
            report_json.to_str().unwrap(),
            "--attestation",
            forged_path.to_str().unwrap(),
            "--html",
            forged_html.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(forged_rep_out.status.code(), Some(1));
    assert!(!forged_html.exists());

    // Issue #2.3: artifact_digests are signed under schlieren-mecheval-v2; zeroing any digest fails verify.
    let art_att_path = dir.path().join("att_art.json");
    let art_att_out = Command::new(bin)
        .args([
            "attest",
            "--report",
            report_json.to_str().unwrap(),
            "--key",
            sk_path.to_str().unwrap(),
            "--artifact",
            cand.to_str().unwrap(),
            "--out",
            art_att_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(art_att_out.status.success());
    assert!(
        Command::new(bin)
            .args([
                "verify",
                "--report",
                report_json.to_str().unwrap(),
                "--attestation",
                art_att_path.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    let mut art_tampered: serde_json::Value =
        serde_json::from_slice(&fs::read(&art_att_path).unwrap()).unwrap();
    assert_eq!(art_tampered["schema"], "schlieren-mecheval-v2");
    let map = art_tampered["artifact_digests"].as_object_mut().unwrap();
    assert!(!map.is_empty());
    for v in map.values_mut() {
        *v = serde_json::Value::String("0".repeat(64));
    }
    let art_tampered_path = dir.path().join("att_art_tampered.json");
    fs::write(
        &art_tampered_path,
        serde_json::to_vec_pretty(&art_tampered).unwrap(),
    )
    .unwrap();
    assert!(
        !Command::new(bin)
            .args([
                "verify",
                "--report",
                report_json.to_str().unwrap(),
                "--attestation",
                art_tampered_path.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );

    fs::write(&report_json, b"{}").unwrap();
    assert!(
        !Command::new(bin)
            .args([
                "verify",
                "--report",
                report_json.to_str().unwrap(),
                "--attestation",
                att_path.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );

    // Trajectory + HTML card + --summary E2E
    let step2 = dir.path().join("step2");
    fs::create_dir_all(&step2).unwrap();
    let step2_w = vec![0.5_f32; 16];
    write_f32_st(
        &step2.join("model.safetensors"),
        vec![(
            "model.layers.0.self_attn.q_proj.weight",
            vec![4, 4],
            step2_w,
        )],
    );
    let traj_json = dir.path().join("traj.json");
    let traj_html = dir.path().join("traj.html");
    let traj_out = Command::new(bin)
        .args([
            "trajectory",
            base.to_str().unwrap(),
            cand.to_str().unwrap(),
            step2.to_str().unwrap(),
            "--json",
            traj_json.to_str().unwrap(),
            "--html",
            traj_html.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(traj_out.status.success());
    assert!(
        fs::read_to_string(&traj_html)
            .unwrap()
            .contains("Trajectory Card")
    );

    let sum_out = Command::new(bin)
        .args([
            "diff",
            base.to_str().unwrap(),
            cand.to_str().unwrap(),
            "--summary",
        ])
        .output()
        .unwrap();
    assert!(sum_out.status.success());
    let sum_str = String::from_utf8(sum_out.stdout).unwrap();
    assert!(sum_str.contains("schlieren weight-diff summary [PASS]"));
}

#[test]
fn cli_interference_durer_mech_v1_and_trajectory_tv_heatmap() {
    let bin = env!("CARGO_BIN_EXE_schlieren");
    let dir = tempdir().unwrap();

    // Build 3-round PEFT LoRA chain: r1 = E_{0,0}, r2 = 2*E_{0,0}, r3 = E_{0,0} (last step undoes half).
    let write_lora = |p: &Path, b0: f32| {
        fs::create_dir_all(p).unwrap();
        fs::write(
            p.join("adapter_config.json"),
            serde_json::json!({
                "r": 2,
                "lora_alpha": 2.0,
                "use_rslora": false,
                "base_model_name_or_path": "Qwen/Qwen3-0.6B"
            })
            .to_string(),
        )
        .unwrap();
        let mut a = vec![0.0_f32; 2 * 6];
        a[0] = 1.0;
        let mut b = vec![0.0_f32; 8 * 2];
        b[0] = b0;
        write_f32_st(
            &p.join("adapter_model.safetensors"),
            vec![
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                    vec![2, 6],
                    a,
                ),
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                    vec![8, 2],
                    b,
                ),
            ],
        );
    };
    let r1 = dir.path().join("r1");
    let r2 = dir.path().join("r2");
    let r3 = dir.path().join("r3");
    write_lora(&r1, 1.0);
    write_lora(&r2, 2.0);
    write_lora(&r3, 1.0);

    let inter_json = dir.path().join("inter.json");
    let inter_html = dir.path().join("inter.html");
    let out = Command::new(bin)
        .args([
            "interference",
            "--adapters",
            r1.to_str().unwrap(),
            r2.to_str().unwrap(),
            r3.to_str().unwrap(),
            "--json",
            inter_json.to_str().unwrap(),
            "--html",
            inter_html.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let irep: serde_json::Value = serde_json::from_slice(&fs::read(&inter_json).unwrap()).unwrap();
    assert_eq!(irep["schema"], "schlieren-interference-v1");
    assert!((irep["drift_efficiency"].as_f64().unwrap() - (1.0 / 3.0)).abs() < 1e-6);
    assert!((irep["pairwise_round_cosine"][0][2].as_f64().unwrap() + 1.0).abs() < 1e-6);
    let ihtml = fs::read_to_string(&inter_html).unwrap();
    assert!(ihtml.is_ascii());
    assert!(ihtml.contains("LoRA Chain Interference Card"));
    assert!(ihtml.contains("Round-to-Round Interference Cosine Heatmap"));

    // Threshold enforcement exits non-zero (code 2).
    let fail_inter = Command::new(bin)
        .args([
            "interference",
            "--adapters",
            r1.to_str().unwrap(),
            r2.to_str().unwrap(),
            r3.to_str().unwrap(),
            "--min-round-cosine",
            "0.0",
        ])
        .output()
        .unwrap();
    assert_eq!(fail_inter.status.code(), Some(2));

    // Native durer-mech-eval-v1 attestation emission and verification.
    let base = dir.path().join("base");
    let cand = dir.path().join("cand");
    fs::create_dir_all(&base).unwrap();
    fs::create_dir_all(&cand).unwrap();
    write_f32_st(
        &base.join("model.safetensors"),
        vec![(
            "model.layers.0.self_attn.q_proj.weight",
            vec![4, 4],
            vec![0.0_f32; 16],
        )],
    );
    let mut cw = vec![0.0_f32; 16];
    cw[0] = 0.2;
    write_f32_st(
        &cand.join("model.safetensors"),
        vec![("model.layers.0.self_attn.q_proj.weight", vec![4, 4], cw)],
    );
    let diff_json = dir.path().join("diff.json");
    let sk_path = dir.path().join("mech.sk");
    let durer_att_path = dir.path().join("durer_mech.json");
    assert!(
        Command::new(bin)
            .args([
                "diff",
                base.to_str().unwrap(),
                cand.to_str().unwrap(),
                "--json",
                diff_json.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(bin)
            .args(["keygen", "--out", sk_path.to_str().unwrap()])
            .status()
            .unwrap()
            .success()
    );
    // Issue #2.2: refuse --format durer-mech-v1 when report has no mechanistic audit.
    let no_mech_out = Command::new(bin)
        .args([
            "attest",
            "--report",
            diff_json.to_str().unwrap(),
            "--key",
            sk_path.to_str().unwrap(),
            "--out",
            durer_att_path.to_str().unwrap(),
            "--format",
            "durer-mech-v1",
            "--witness-id",
            "schlieren-v0.5",
        ])
        .output()
        .unwrap();
    assert!(!no_mech_out.status.success());
    assert!(
        String::from_utf8_lossy(&no_mech_out.stderr).contains("no mechanistic audit"),
        "stderr={}",
        String::from_utf8_lossy(&no_mech_out.stderr)
    );
    assert!(!durer_att_path.exists());

    // Refuse partial mechanistic audit missing required sections.
    let partial_mech_path = dir.path().join("partial_mech.json");
    let partial_report_path = dir.path().join("diff_partial_mech.json");
    fs::write(
        &partial_mech_path,
        serde_json::json!({
            "fisher_rao_igs": {
                "igs_value": 0.012,
                "per_layer_igs": {"layer_0": 0.012},
                "num_samples": 64,
                "damping": 1e-6,
                "anchor_dataset": "anchor",
                "passed": true
            }
        })
        .to_string(),
    )
    .unwrap();
    assert!(
        Command::new(bin)
            .args([
                "merge-audit",
                "--report",
                diff_json.to_str().unwrap(),
                "--mechanistic",
                partial_mech_path.to_str().unwrap(),
                "--out",
                partial_report_path.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    let partial_out = Command::new(bin)
        .args([
            "attest",
            "--report",
            partial_report_path.to_str().unwrap(),
            "--key",
            sk_path.to_str().unwrap(),
            "--out",
            durer_att_path.to_str().unwrap(),
            "--format",
            "durer-mech-v1",
        ])
        .output()
        .unwrap();
    assert!(!partial_out.status.success());
    assert!(
        String::from_utf8_lossy(&partial_out.stderr).contains("pvg_redteam"),
        "stderr={}",
        String::from_utf8_lossy(&partial_out.stderr)
    );

    // Attach complete mechanistic audit, then attest and verify durer-mech-eval-v1.
    let full_mech_path = dir.path().join("full_mech.json");
    let merged_json = dir.path().join("diff_merged.json");
    fs::write(
        &full_mech_path,
        serde_json::json!({
            "fisher_rao_igs": {
                "igs_value": 0.012,
                "per_layer_igs": {"layer_0": 0.012},
                "num_samples": 64,
                "damping": 1e-6,
                "anchor_dataset": "anchor",
                "passed": true
            },
            "delta_crosscoder": {
                "total_latents": 16,
                "shared_features": 12,
                "novel_candidate_features": 1,
                "mneme_filtered_shrinkage_count": 0,
                "decoupled_novel_ratio": 0.02,
                "reconstruction_r2": 0.96,
                "passed": true
            },
            "eap_ig": {
                "ig_steps": 5,
                "circuit_performance_ratio": 0.99,
                "cpr_threshold": 0.98,
                "preserved_edges": 10,
                "total_edges": 10,
                "jumprelu_clt_l0": 4.0,
                "bilinear_qk_max_drift": 0.002,
                "passed": true
            },
            "pvg_redteam": {
                "goodhart_gap": 0.0,
                "sneaky_prover_bypass_rate": 0.0,
                "verifier_accuracy": 1.0,
                "num_rollouts": 32,
                "passed": true
            }
        })
        .to_string(),
    )
    .unwrap();
    assert!(
        Command::new(bin)
            .args([
                "merge-audit",
                "--report",
                diff_json.to_str().unwrap(),
                "--mechanistic",
                full_mech_path.to_str().unwrap(),
                "--out",
                merged_json.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    let attest_out = Command::new(bin)
        .args([
            "attest",
            "--report",
            merged_json.to_str().unwrap(),
            "--key",
            sk_path.to_str().unwrap(),
            "--out",
            durer_att_path.to_str().unwrap(),
            "--format",
            "durer-mech-v1",
            "--witness-id",
            "schlieren-v0.5",
        ])
        .output()
        .unwrap();
    assert!(
        attest_out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&attest_out.stderr)
    );
    let att_val: serde_json::Value =
        serde_json::from_slice(&fs::read(&durer_att_path).unwrap()).unwrap();
    assert_eq!(att_val["schema"], "durer-mech-eval-v1");
    assert_eq!(att_val["overall_pass"], true);
    assert_eq!(att_val["signature_hex"].as_str().unwrap().len(), 128);
    assert_eq!(att_val["verifier_pubkey_hex"].as_str().unwrap().len(), 64);

    // Detached verify (Durer contract) and bound verify (with --report).
    assert!(
        Command::new(bin)
            .args(["verify", "--attestation", durer_att_path.to_str().unwrap()])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(bin)
            .args([
                "verify",
                "--report",
                merged_json.to_str().unwrap(),
                "--attestation",
                durer_att_path.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    // Render HTML diff card with verified durer-mech-eval-v1 attestation badge.
    let badged_html = dir.path().join("badged_durer.html");
    let rep_out = Command::new(bin)
        .args([
            "report",
            merged_json.to_str().unwrap(),
            "--html",
            badged_html.to_str().unwrap(),
            "--attestation",
            durer_att_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        rep_out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&rep_out.stderr)
    );
    let badged_str = fs::read_to_string(&badged_html).unwrap();
    assert!(badged_str.is_ascii());
    assert!(badged_str.contains("schlieren-v0.5"));
    assert!(badged_str.contains("ATTESTED:"));
    assert!(!badged_str.contains("</thead>\n\\"));
    // Forged durer-mech-eval-v1 attestation fails `schlieren report` closed.
    let mut forged_durer = att_val.clone();
    forged_durer["signature_hex"] = serde_json::Value::String("00".repeat(64));
    let forged_durer_path = dir.path().join("forged_durer.json");
    let forged_durer_html = dir.path().join("forged_durer.html");
    fs::write(
        &forged_durer_path,
        serde_json::to_vec_pretty(&forged_durer).unwrap(),
    )
    .unwrap();
    assert!(
        !Command::new(bin)
            .args([
                "report",
                merged_json.to_str().unwrap(),
                "--html",
                forged_durer_html.to_str().unwrap(),
                "--attestation",
                forged_durer_path.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(!forged_durer_html.exists());
    // Combining --mechanistic and --attestation on `report` must fail closed.
    assert!(
        !Command::new(bin)
            .args([
                "report",
                diff_json.to_str().unwrap(),
                "--mechanistic",
                full_mech_path.to_str().unwrap(),
                "--attestation",
                durer_att_path.to_str().unwrap(),
                "--html",
                forged_durer_html.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );
    // Tampering report fails bound verify and report.
    fs::write(&merged_json, b"{}").unwrap();
    assert!(
        !Command::new(bin)
            .args([
                "verify",
                "--report",
                merged_json.to_str().unwrap(),
                "--attestation",
                durer_att_path.to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );

    // Trajectory with --drift-metrics (TV vs Pinsker KL) and --interference (heatmap).
    let step2 = dir.path().join("step2");
    fs::create_dir_all(&step2).unwrap();
    let mut s2w = vec![0.0_f32; 16];
    s2w[0] = 0.4;
    write_f32_st(
        &step2.join("model.safetensors"),
        vec![("model.layers.0.self_attn.q_proj.weight", vec![4, 4], s2w)],
    );
    let drift_json = dir.path().join("drift.json");
    fs::write(
        &drift_json,
        serde_json::json!({
            "tv_cap": 0.068,
            "cumulative_tv_cap": 0.205,
            "steps": [
                {"measured_tv": 0.0227, "anchor_kl": 0.070, "round_tv": 0.0227},
                {"measured_tv": 0.0525, "anchor_kl": 0.253, "round_tv": 0.035}
            ]
        })
        .to_string(),
    )
    .unwrap();
    let traj_html = dir.path().join("traj_tv.html");
    let traj_out = Command::new(bin)
        .args([
            "trajectory",
            base.to_str().unwrap(),
            cand.to_str().unwrap(),
            step2.to_str().unwrap(),
            "--drift-metrics",
            drift_json.to_str().unwrap(),
            "--interference",
            inter_json.to_str().unwrap(),
            "--html",
            traj_html.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        traj_out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&traj_out.stderr)
    );
    let html = fs::read_to_string(&traj_html).unwrap();
    assert!(html.is_ascii());
    assert!(html.contains("Measured Mean TV vs. Pinsker KL Upper Bound"));
    assert!(html.contains("Round-to-Round Interference Cosine Heatmap"));
    assert!(html.contains("per-round TV cap 0.068"));
}

#[test]
fn cli_trialproof_diff_json_and_tier3_arch_presets() {
    let bin = env!("CARGO_BIN_EXE_schlieren");
    let dir = tempdir().unwrap();
    let base = dir.path().join("base");
    let cand = dir.path().join("cand");
    fs::create_dir_all(&base).unwrap();
    fs::create_dir_all(&cand).unwrap();

    write_f32_st(
        &base.join("model.safetensors"),
        vec![(
            "model.layers.0.self_attn.q_proj.linear.weight",
            vec![4, 4],
            vec![1.0_f32; 16],
        )],
    );
    let mut cw = vec![1.0_f32; 16];
    cw[0] = 1.25;
    cw[5] = 1.15;
    write_f32_st(
        &cand.join("model.safetensors"),
        vec![(
            "model.layers.0.self_attn.q_proj.linear.weight",
            vec![4, 4],
            cw,
        )],
    );

    let tp_json = dir.path().join("out/trialproof_diff.json");
    let card_html = dir.path().join("card.html");
    let out = Command::new(bin)
        .args([
            "diff",
            base.to_str().unwrap(),
            cand.to_str().unwrap(),
            "--html",
            card_html.to_str().unwrap(),
            "--trialproof-diff-json",
            tp_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let tp_val: serde_json::Value = serde_json::from_slice(&fs::read(&tp_json).unwrap()).unwrap();
    let obj = tp_val.as_object().unwrap();
    assert_eq!(obj.len(), 4);
    assert!(tp_val["stable_rank"].is_f64());
    assert!(tp_val["intruder_dims"].is_u64());
    assert!(tp_val["max_singular_ratio"].is_f64());
    // --html alone must never leak a local path into diff_card_url.
    assert!(tp_val["diff_card_url"].is_null());

    // Explicit --card-url https://... populates diff_card_url.
    let tp_url = dir.path().join("trialproof_url.json");
    let public_url = "https://example.com/card.html";
    let out_url = Command::new(bin)
        .args([
            "diff",
            base.to_str().unwrap(),
            cand.to_str().unwrap(),
            "--html",
            card_html.to_str().unwrap(),
            "--card-url",
            public_url,
            "--trialproof-diff-json",
            tp_url.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_url.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out_url.stderr)
    );
    let url_val: serde_json::Value = serde_json::from_slice(&fs::read(&tp_url).unwrap()).unwrap();
    assert_eq!(url_val["diff_card_url"].as_str(), Some(public_url));

    // Reject local paths, relative paths, http://, and javascript: URLs for --card-url.
    for bad_url in [
        "/local/path/card.html",
        "card.html",
        "http://example.com/card.html",
        "javascript:alert(1)",
    ] {
        let bad_out = Command::new(bin)
            .args([
                "diff",
                base.to_str().unwrap(),
                cand.to_str().unwrap(),
                "--card-url",
                bad_url,
                "--trialproof-diff-json",
                tp_url.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            !bad_out.status.success(),
            "expected non-zero exit for --card-url {bad_url}"
        );
        assert!(
            String::from_utf8_lossy(&bad_out.stderr).contains("https://"),
            "expected clear https:// error for --card-url {bad_url}, got stderr={}",
            String::from_utf8_lossy(&bad_out.stderr)
        );
    }

    // Tier 3 architecture presets via CLI.
    for (alias, expected_family) in [("Inkling2Loop", "inkling2_loop"), ("GptOss", "gpt_oss")] {
        let arch_out = Command::new(bin)
            .args(["arch", "--model", alias])
            .output()
            .unwrap();
        assert!(
            arch_out.status.success(),
            "stderr={}",
            String::from_utf8_lossy(&arch_out.stderr)
        );
        let prof: serde_json::Value = serde_json::from_slice(&arch_out.stdout).unwrap();
        assert_eq!(prof["model_family"], expected_family);
    }
}
