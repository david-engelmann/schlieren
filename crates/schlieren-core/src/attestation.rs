use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};

use crate::error::SchlierenError;
use crate::safetensors_io::blake3_hex;

/// Standalone schlieren `MechEval` attestation schema identifier.
pub const MECHEVAL_ATTESTATION_SCHEMA: &str = "schlieren-mecheval-v1";

/// Domain separation prefix for standalone schlieren `MechEval` Ed25519 signatures.
pub const SCHLIEREN_MECHEVAL_DOMAIN_SEP: &[u8] = b"SCHLIEREN-MECHEVAL-V1\0";

/// Domain separation prefix compatible with `DURER-COMMIT-V1` Ring-1 `WitnessAttestation`.
pub const DURER_COMMIT_DOMAIN_SEP: &[u8] = b"DURER-COMMIT-V1\0";

/// Standalone Ed25519 `MechEval` attestation bound to a BLAKE3 report digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MechEvalAttestation {
    /// Attestation schema version (`schlieren-mecheval-v1`).
    pub schema: String,
    /// Witness identifier (e.g. `schlieren_mecheval_1`).
    pub witness_id: String,
    /// Witness role (`MechEval`).
    pub role: String,
    /// Target model or adapter identifier.
    pub target_model: String,
    /// Report schema version (`schlieren-diff-v1`).
    pub report_schema: String,
    /// Lowercase 64-char BLAKE3 digest of the canonical JSON diff report bytes.
    pub report_blake3_hex: String,
    /// Whether the audited report satisfied all configured gate thresholds.
    pub gate_passed: bool,
    /// Optional artifact file BLAKE3 digests included in the audit provenance.
    pub artifact_digests: BTreeMap<String, String>,
    /// Signer's 32-byte Ed25519 verifying key encoded as 64-char lowercase hex.
    pub pubkey_hex: String,
    /// 64-byte Ed25519 signature over `canonical_mecheval_message` encoded as 128-char hex.
    pub signature_hex: String,
}

/// Durer-compatible timescale tag for optional `DURER-COMMIT-V1` witness emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DurerTimescale {
    /// Fast inference-time / ephemeral timescale.
    Tau0,
    /// LoRA / short-horizon adaptation timescale.
    Tau1,
    /// Medium continual-learning timescale.
    Tau2,
    /// Consolidation timescale.
    Tau3,
    /// Slow structural timescale.
    Tau4,
    /// Base-weight milestone timescale.
    Tau5,
}

impl DurerTimescale {
    /// Canonical string representation used in `DURER-COMMIT-V1` framing.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Tau0 => "Tau0",
            Self::Tau1 => "Tau1",
            Self::Tau2 => "Tau2",
            Self::Tau3 => "Tau3",
            Self::Tau4 => "Tau4",
            Self::Tau5 => "Tau5",
        }
    }

    /// Parse a timescale name (`Tau0`..`Tau5`).
    pub fn parse(raw: &str) -> Result<Self, SchlierenError> {
        match raw.trim() {
            "Tau0" => Ok(Self::Tau0),
            "Tau1" => Ok(Self::Tau1),
            "Tau2" => Ok(Self::Tau2),
            "Tau3" => Ok(Self::Tau3),
            "Tau4" => Ok(Self::Tau4),
            "Tau5" => Ok(Self::Tau5),
            other => Err(SchlierenError::InvalidInput(format!(
                "invalid timescale '{other}' (expected Tau0..Tau5)"
            ))),
        }
    }
}

/// Optional Durer Ring-1 `WitnessAttestation` JSON fragment (`role = "MechEval"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DurerWitnessAttestation {
    /// Witness identifier.
    pub witness_id: String,
    /// Witness role (`MechEval`).
    pub role: String,
    /// Hex-encoded Ed25519 signature over `canonical_durer_commit_message`.
    pub signature_hex: String,
}

/// Build the exact domain-separated payload signed for `schlieren-mecheval-v1`.
pub fn canonical_mecheval_message(
    witness_id: &str,
    target_model: &str,
    report_blake3_hex: &str,
    gate_passed: bool,
) -> Vec<u8> {
    let mut msg = Vec::with_capacity(160);
    msg.extend_from_slice(SCHLIEREN_MECHEVAL_DOMAIN_SEP);
    msg.extend_from_slice(witness_id.as_bytes());
    msg.push(0);
    msg.extend_from_slice(target_model.as_bytes());
    msg.push(0);
    msg.extend_from_slice(report_blake3_hex.as_bytes());
    msg.push(0);
    msg.push(u8::from(gate_passed));
    msg
}

/// Build the exact `DURER-COMMIT-V1` canonical byte payload for optional `MechEval` witness interop.
pub fn canonical_durer_commit_message(
    timescale: DurerTimescale,
    target_model: &str,
    base_weight_version: u64,
    artifact_digest_hex: &str,
) -> Vec<u8> {
    let mut msg = Vec::with_capacity(128);
    msg.extend_from_slice(DURER_COMMIT_DOMAIN_SEP);
    msg.extend_from_slice(timescale.as_str().as_bytes());
    msg.push(0);
    msg.extend_from_slice(target_model.as_bytes());
    msg.push(0);
    msg.extend_from_slice(&base_weight_version.to_be_bytes());
    msg.extend_from_slice(artifact_digest_hex.as_bytes());
    msg
}

/// Validate a 64-character hex string representing a 32-byte BLAKE3 digest or Ed25519 key.
pub fn validate_hex_32(raw: &str) -> Result<[u8; 32], SchlierenError> {
    let bytes = hex::decode(raw.trim())
        .map_err(|e| SchlierenError::InvalidDigest(format!("invalid hex: {e}")))?;
    let arr: [u8; 32] = bytes.try_into().map_err(|v: Vec<u8>| {
        SchlierenError::InvalidDigest(format!("expected 32 bytes, got {}", v.len()))
    })?;
    Ok(arr)
}

/// Generate a fresh Ed25519 signing key from OS entropy.
pub fn generate_ed25519_signing_key() -> Result<SigningKey, SchlierenError> {
    let mut seed = [0_u8; 32];
    getrandom::fill(&mut seed)
        .map_err(|e| SchlierenError::InvalidSignature(format!("OS RNG failure: {e}")))?;
    Ok(SigningKey::from_bytes(&seed))
}

/// Write an Ed25519 32-byte seed as lowercase hex with strict `0600` permissions on Unix.
pub fn save_signing_key_hex(path: &Path, sk: &SigningKey) -> Result<(), SchlierenError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let hex_str = format!("{}\n", hex::encode(sk.to_bytes()));
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .mode(0o600)
            .open(path)?;
        f.write_all(hex_str.as_bytes())?;
    }
    #[cfg(not(unix))]
    {
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(path)?;
        f.write_all(hex_str.as_bytes())?;
    }
    Ok(())
}

/// Enforce `0600` or stricter permissions on Unix private key files.
#[cfg(unix)]
pub fn enforce_keyfile_permissions(path: &Path) -> Result<(), SchlierenError> {
    use std::os::unix::fs::PermissionsExt;
    let meta = fs::metadata(path)?;
    let mode = meta.permissions().mode() & 0o777;
    if mode & 0o077 != 0 {
        return Err(SchlierenError::InsecureKeyPermissions {
            path: path.display().to_string(),
            mode,
        });
    }
    Ok(())
}

/// Enforce keyfile permissions (no-op on non-Unix platforms).
#[cfg(not(unix))]
pub fn enforce_keyfile_permissions(_path: &Path) -> Result<(), SchlierenError> {
    Ok(())
}

/// Load a 32-byte raw or 64-char hex Ed25519 signing key from disk after permission checks.
pub fn load_signing_key(path: &Path) -> Result<SigningKey, SchlierenError> {
    if !path.is_file() {
        return Err(SchlierenError::NotFound(format!(
            "signing key file not found: {}",
            path.display()
        )));
    }
    enforce_keyfile_permissions(path)?;
    let raw = fs::read(path)?;
    if raw.len() == 32 {
        let arr: [u8; 32] = raw.try_into().expect("32 bytes");
        return Ok(SigningKey::from_bytes(&arr));
    }
    let text = std::str::from_utf8(&raw).map_err(|_| {
        SchlierenError::InvalidSignature("signing key is not valid UTF-8 hex".to_string())
    })?;
    parse_signing_key_hex(text)
}

/// Parse a 64-char hex Ed25519 signing key seed.
pub fn parse_signing_key_hex(sk_hex: &str) -> Result<SigningKey, SchlierenError> {
    let seed = validate_hex_32(sk_hex)?;
    Ok(SigningKey::from_bytes(&seed))
}

/// Sign a byte message with Ed25519 and return lowercase hex.
pub fn sign_hex(sk: &SigningKey, msg: &[u8]) -> String {
    let sig: Signature = sk.sign(msg);
    hex::encode(sig.to_bytes())
}

/// Strictly verify an Ed25519 hex signature against `vk` and `msg`.
pub fn verify_hex(vk: &VerifyingKey, msg: &[u8], sig_hex: &str) -> Result<(), SchlierenError> {
    let sig_bytes = hex::decode(sig_hex.trim())
        .map_err(|e| SchlierenError::InvalidSignature(format!("invalid signature hex: {e}")))?;
    let sig_arr: [u8; 64] = sig_bytes.try_into().map_err(|v: Vec<u8>| {
        SchlierenError::InvalidSignature(format!("expected 64 signature bytes, got {}", v.len()))
    })?;
    let sig = Signature::from_bytes(&sig_arr);
    vk.verify_strict(msg, &sig).map_err(|e| {
        SchlierenError::InvalidSignature(format!("signature verification failed: {e}"))
    })
}

/// Sign a `MechEvalAttestation` bound to `report_bytes`.
pub fn sign_mecheval_attestation(
    report_bytes: &[u8],
    report_schema: &str,
    gate_passed: bool,
    target_model: &str,
    witness_id: &str,
    artifact_digests: BTreeMap<String, String>,
    sk: &SigningKey,
) -> MechEvalAttestation {
    let report_blake3_hex = blake3_hex(report_bytes);
    let msg = canonical_mecheval_message(witness_id, target_model, &report_blake3_hex, gate_passed);
    let pubkey_hex = hex::encode(sk.verifying_key().to_bytes());
    let signature_hex = sign_hex(sk, &msg);
    MechEvalAttestation {
        schema: MECHEVAL_ATTESTATION_SCHEMA.to_string(),
        witness_id: witness_id.to_string(),
        role: "MechEval".to_string(),
        target_model: target_model.to_string(),
        report_schema: report_schema.to_string(),
        report_blake3_hex,
        gate_passed,
        artifact_digests,
        pubkey_hex,
        signature_hex,
    }
}

/// Fail-closed verification of a `MechEvalAttestation` against `report_bytes` and optional pinned pubkey.
pub fn verify_mecheval_attestation(
    report_bytes: &[u8],
    attestation: &MechEvalAttestation,
    expected_pubkey_hex: Option<&str>,
) -> Result<(), SchlierenError> {
    if attestation.schema != MECHEVAL_ATTESTATION_SCHEMA {
        return Err(SchlierenError::InvalidInput(format!(
            "unexpected attestation schema '{}'",
            attestation.schema
        )));
    }
    if attestation.role != "MechEval" {
        return Err(SchlierenError::InvalidInput(format!(
            "unexpected witness role '{}'",
            attestation.role
        )));
    }
    let actual_digest = blake3_hex(report_bytes);
    if actual_digest != attestation.report_blake3_hex {
        return Err(SchlierenError::InvalidDigest(format!(
            "report BLAKE3 mismatch: expected {}, got {}",
            attestation.report_blake3_hex, actual_digest
        )));
    }
    if let Some(expected_pk) = expected_pubkey_hex
        && expected_pk.trim() != attestation.pubkey_hex
    {
        return Err(SchlierenError::InvalidSignature(
            "attestation public key does not match pinned key".to_string(),
        ));
    }

    let pk_bytes = validate_hex_32(&attestation.pubkey_hex)?;
    let vk = VerifyingKey::from_bytes(&pk_bytes)
        .map_err(|e| SchlierenError::InvalidSignature(format!("invalid Ed25519 pubkey: {e}")))?;
    let msg = canonical_mecheval_message(
        &attestation.witness_id,
        &attestation.target_model,
        &attestation.report_blake3_hex,
        attestation.gate_passed,
    );
    verify_hex(&vk, &msg, &attestation.signature_hex)
}

/// Sign an optional `DURER-COMMIT-V1` `MechEval` witness fragment.
pub fn sign_durer_mecheval_witness(
    witness_id: &str,
    sk: &SigningKey,
    timescale: DurerTimescale,
    target_model: &str,
    base_weight_version: u64,
    artifact_digest_hex: &str,
) -> Result<DurerWitnessAttestation, SchlierenError> {
    validate_hex_32(artifact_digest_hex)?;
    let msg = canonical_durer_commit_message(
        timescale,
        target_model,
        base_weight_version,
        artifact_digest_hex,
    );
    Ok(DurerWitnessAttestation {
        witness_id: witness_id.to_string(),
        role: "MechEval".to_string(),
        signature_hex: sign_hex(sk, &msg),
    })
}

/// Verify an optional `DURER-COMMIT-V1` `MechEval` witness fragment.
pub fn verify_durer_mecheval_witness(
    vk: &VerifyingKey,
    witness: &DurerWitnessAttestation,
    timescale: DurerTimescale,
    target_model: &str,
    base_weight_version: u64,
    artifact_digest_hex: &str,
) -> Result<(), SchlierenError> {
    if witness.role != "MechEval" {
        return Err(SchlierenError::InvalidInput(format!(
            "expected MechEval role, got '{}'",
            witness.role
        )));
    }
    validate_hex_32(artifact_digest_hex)?;
    let msg = canonical_durer_commit_message(
        timescale,
        target_model,
        base_weight_version,
        artifact_digest_hex,
    );
    verify_hex(vk, &msg, &witness.signature_hex)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn sign_and_verify_mecheval_detects_tampering() {
        let sk = generate_ed25519_signing_key().unwrap();
        let pk_hex = hex::encode(sk.verifying_key().to_bytes());
        let report_bytes = br#"{"schema":"schlieren-diff-v1","gate":{"passed":true}}"#;

        let att = sign_mecheval_attestation(
            report_bytes,
            "schlieren-diff-v1",
            true,
            "Qwen/Qwen3-0.6B",
            "mech_1",
            BTreeMap::new(),
            &sk,
        );
        verify_mecheval_attestation(report_bytes, &att, Some(&pk_hex)).unwrap();

        let tampered = br#"{"schema":"schlieren-diff-v1","gate":{"passed":false}}"#;
        assert!(verify_mecheval_attestation(tampered, &att, Some(&pk_hex)).is_err());
    }

    #[test]
    fn durer_commit_v1_interop_and_keyfile_permissions() {
        let dir = tempdir().unwrap();
        let key_path = dir.path().join("mech.sk");
        let sk = generate_ed25519_signing_key().unwrap();
        save_signing_key_hex(&key_path, &sk).unwrap();
        let loaded = load_signing_key(&key_path).unwrap();
        assert_eq!(loaded.to_bytes(), sk.to_bytes());

        let digest = blake3_hex(b"attestation-json");
        let wit = sign_durer_mecheval_witness(
            "mech_witness_1",
            &loaded,
            DurerTimescale::Tau1,
            "Qwen/Qwen3-0.6B",
            3,
            &digest,
        )
        .unwrap();
        verify_durer_mecheval_witness(
            &loaded.verifying_key(),
            &wit,
            DurerTimescale::Tau1,
            "Qwen/Qwen3-0.6B",
            3,
            &digest,
        )
        .unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&key_path, fs::Permissions::from_mode(0o644)).unwrap();
            assert!(matches!(
                load_signing_key(&key_path),
                Err(SchlierenError::InsecureKeyPermissions { .. })
            ));
        }
    }
}
