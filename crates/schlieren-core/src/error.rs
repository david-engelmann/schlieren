use thiserror::Error;

/// Unified error type for `schlieren-core`.
#[derive(Debug, Error)]
pub enum SchlierenError {
    /// Underlying filesystem or I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Safetensors header or tensor parsing failure.
    #[error("safetensors error: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),

    /// JSON serialization or deserialization failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Invalid user input, configuration, or artifact layout.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Non-finite (`NaN` or `Inf`) element encountered while decoding tensor weights.
    #[error("non-finite weight in tensor '{tensor}' at element index {index}")]
    NonFiniteWeight {
        /// Tensor name containing the non-finite element.
        tensor: String,
        /// Flat element index where the non-finite value was found.
        index: usize,
    },

    /// Base and candidate tensors have incompatible shapes.
    #[error("shape mismatch for tensor '{tensor}': base={base:?}, candidate={candidate:?}")]
    ShapeMismatch {
        /// Tensor name with mismatched shapes.
        tensor: String,
        /// Base tensor shape.
        base: Vec<usize>,
        /// Candidate tensor shape.
        candidate: Vec<usize>,
    },

    /// Tensor uses an unsupported floating-point or integer dtype.
    #[error("unsupported dtype {dtype:?} for tensor '{tensor}'")]
    UnsupportedDtype {
        /// Tensor name.
        tensor: String,
        /// Safetensors dtype descriptor.
        dtype: safetensors::Dtype,
    },

    /// Expected file, directory, tensor, or preset was not found.
    #[error("not found: {0}")]
    NotFound(String),

    /// Hex or BLAKE3 digest format/comparison failure.
    #[error("invalid digest: {0}")]
    InvalidDigest(String),

    /// Ed25519 signature decoding or strict verification failure.
    #[error("invalid signature: {0}")]
    InvalidSignature(String),

    /// Private key file permissions are overly permissive on Unix.
    #[error(
        "insecure keyfile permissions for '{path}' (mode {mode:04o}; expected 0600 or stricter)"
    )]
    InsecureKeyPermissions {
        /// Keyfile path.
        path: String,
        /// Observed Unix permission bits.
        mode: u32,
    },
}
