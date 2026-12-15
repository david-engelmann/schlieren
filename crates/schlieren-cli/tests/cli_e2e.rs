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
