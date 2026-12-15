//! Zero-copy `safetensors` weight-diff geometry, `GMT-Hybrid` symmetry invariants,
//! and Ed25519 `MechEval` attestations for open-weight model checkpoints.

pub mod arch;
pub mod attestation;
pub mod diff;
pub mod dtype;
pub mod error;
pub mod linalg;
pub mod safetensors_io;

pub use arch::{
    ArchitectureProfile, LayerGroupSpec, all_arch_presets, detect_architecture, get_arch_preset,
    parse_layer_and_module,
};
pub use attestation::{
    DURER_COMMIT_DOMAIN_SEP, DurerTimescale, DurerWitnessAttestation, MECHEVAL_ATTESTATION_SCHEMA,
    MechEvalAttestation, SCHLIEREN_MECHEVAL_DOMAIN_SEP, canonical_durer_commit_message,
    canonical_mecheval_message, enforce_keyfile_permissions, generate_ed25519_signing_key,
    load_signing_key, parse_signing_key_hex, save_signing_key_hex, sign_durer_mecheval_witness,
    sign_hex, sign_mecheval_attestation, validate_hex_32, verify_durer_mecheval_witness,
    verify_hex, verify_mecheval_attestation,
};
pub use diff::{
    DIFF_REPORT_SCHEMA, DiffConfig, DiffReport, DiffSummary, GateVerdict, GatedDeltaNetGramMetric,
    GatedQSplitMetric, GemmaKEqVLayerStatus, GmtHybridReport, LayerSummary, TensorDiffMetric,
    diff_checkpoints, inspect_artifact,
};
pub use dtype::{bf16_to_f64, decode_tensor_f64, f16_to_f64};
pub use error::SchlierenError;
pub use linalg::{
    SvdSummary, bilinear_qk_gram_drift, cosine_similarity, exact_lora_svd, frobenius_norm,
    jacobi_symmetric_eigenvalues, orthogonal_gram_drift, thin_qr, top_k_singular_values_dense,
};
pub use safetensors_io::{
    CheckpointIndex, CheckpointKind, CheckpointReader, LoraConfig, MmapShard, blake3_file_hex,
    blake3_hex, digest_artifact_path,
};
