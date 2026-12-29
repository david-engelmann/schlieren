//! Zero-copy `safetensors` weight-diff geometry, `GMT-Hybrid` symmetry invariants,
//! and Ed25519 `MechEval` attestations for open-weight model checkpoints.
//!
//! ```
//! use schlieren_core::{DiffConfig, blake3_hex};
//!
//! let cfg = DiffConfig::default();
//! assert_eq!(cfg.top_k, 3);
//! assert_eq!(blake3_hex(b"schlieren").len(), 64);
//! ```

pub mod arch;
pub mod attestation;
pub mod diff;
pub mod dtype;
pub mod error;
pub mod gguf_io;
pub mod interference;
pub mod linalg;
pub mod safetensors_io;
pub mod trajectory;

pub use arch::{
    ArchitectureProfile, LayerGroupSpec, all_arch_presets, detect_architecture, get_arch_preset,
    parse_layer_and_module,
};
pub use attestation::{
    DURER_COMMIT_DOMAIN_SEP, DURER_MECH_EVAL_DOMAIN_SEP, DURER_MECH_EVAL_SCHEMA,
    DurerMechEvalAttestation, DurerTimescale, DurerWitnessAttestation, MECHEVAL_ATTESTATION_SCHEMA,
    MECHEVAL_ATTESTATION_SCHEMA_V2, MechEvalAttestation, SCHLIEREN_MECHEVAL_DOMAIN_SEP,
    SCHLIEREN_MECHEVAL_DOMAIN_SEP_V2, canonical_durer_commit_message,
    canonical_durer_mech_eval_message, canonical_mecheval_message, canonical_mecheval_message_v2,
    enforce_keyfile_permissions, generate_ed25519_signing_key, load_signing_key,
    parse_signing_key_hex, save_signing_key_hex, sign_durer_mech_eval_attestation,
    sign_durer_mecheval_witness, sign_hex, sign_mecheval_attestation, validate_hex_32,
    verify_durer_mech_eval_attestation, verify_durer_mecheval_witness, verify_hex,
    verify_mecheval_attestation, verify_mecheval_signature,
};
pub use diff::{
    ContrastiveLogitResult, DIFF_REPORT_SCHEMA, DeltaCrosscoderResult, DiffConfig, DiffReport,
    DiffSummary, DoraLayerMetric, EapIgResult, FisherRaoIgsResult, GateVerdict,
    GatedDeltaNetGramMetric, GatedQSplitMetric, GemmaKEqVLayerStatus, GmtHybridReport,
    GqaHeadMetric, LayerSummary, MERGE_VERIFY_SCHEMA, MechanisticAuditReport,
    MergeVerificationReport, MoeRouterMetric, PvgRedTeamResult, RepresentationDriftResult,
    TensorDiffMetric, TensorMergeMismatch, TrialproofSchlierenDiff, attach_mechanistic_audit,
    diff_checkpoints, inspect_artifact, verify_lora_merge,
};
pub use dtype::{bf16_to_f64, decode_tensor_f64, f8_e4m3_to_f64, f8_e5m2_to_f64, f16_to_f64};
pub use error::SchlierenError;
pub use gguf_io::{GgmlType, GgufFile, GgufMetadata, GgufTensorInfo, decode_gguf_bytes};
pub use interference::{
    INTERFERENCE_REPORT_SCHEMA, InterferenceConfig, InterferenceReport, ModuleInterferenceMetric,
    RoundTransitionMetric, analyze_lora_interference,
};
pub use linalg::{
    FactorizedSubspace, PrincipalAngleSummary, SvdSummary, bilinear_qk_gram_drift,
    cosine_similarity, exact_lora_svd, factorized_frobenius_inner, factorized_left_subspace,
    frobenius_norm, intruder_dimension_score, intruder_dimension_score_from_u,
    jacobi_symmetric_eigenpairs, jacobi_symmetric_eigenvalues, orthogonal_gram_drift,
    projected_factorized_frob_sq, subspace_principal_angles, thin_qr, top_k_singular_values_dense,
    top_left_singular_vector, top_left_singular_vector_lora,
};
pub use safetensors_io::{
    CheckpointIndex, CheckpointKind, CheckpointReader, LoraConfig, MmapShard, TinyLoraPayload,
    blake3_file_hex, blake3_hex, detect_quant_scheme, digest_artifact_path,
};
pub use trajectory::{
    TRAJECTORY_REPORT_SCHEMA, TrajectoryReport, TrajectoryStepMetric, analyze_trajectory,
};
