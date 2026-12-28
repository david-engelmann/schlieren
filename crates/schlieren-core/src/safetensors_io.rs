use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use memmap2::Mmap;
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::dtype::decode_tensor_f64;
use crate::error::SchlierenError;
use crate::gguf_io::GgufFile;

/// Compute lowercase 64-char hex BLAKE3 digest of an in-memory byte slice.
pub fn blake3_hex(data: &[u8]) -> String {
    hex::encode(blake3::hash(data).as_bytes())
}

/// Compute lowercase 64-char hex BLAKE3 digest of a file via streaming reads.
pub fn blake3_file_hex(path: &Path) -> Result<String, SchlierenError> {
    let mut file = File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0_u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize().as_bytes()))
}

/// Hash an artifact file or directory (sorted relative paths) using streaming BLAKE3.
pub fn digest_artifact_path(path: &Path) -> Result<BTreeMap<String, String>, SchlierenError> {
    let mut out = BTreeMap::new();
    if path.is_file() {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("artifact")
            .to_string();
        out.insert(name, blake3_file_hex(path)?);
        return Ok(out);
    }
    if !path.is_dir() {
        return Err(SchlierenError::NotFound(format!(
            "artifact path not found: {}",
            path.display()
        )));
    }
    collect_file_digests(path, path, &mut out)?;
    Ok(out)
}

fn collect_file_digests(
    root: &Path,
    dir: &Path,
    out: &mut BTreeMap<String, String>,
) -> Result<(), SchlierenError> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir)? {
        entries.push(entry?.path());
    }
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_file_digests(root, &path, out)?;
        } else if path.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| SchlierenError::InvalidInput(e.to_string()))?
                .to_string_lossy()
                .replace('\\', "/");
            out.insert(rel, blake3_file_hex(&path)?);
        }
    }
    Ok(())
}

/// Read-only memory-mapped `.safetensors` shard.
pub struct MmapShard {
    mmap: Mmap,
}

impl MmapShard {
    /// Open a `.safetensors` file via read-only zero-copy memory map.
    pub fn open(path: &Path) -> Result<Self, SchlierenError> {
        let file = File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(SchlierenError::InvalidInput(format!(
                "safetensors path is not a regular file: {}",
                path.display()
            )));
        }
        // SAFETY: The file is opened read-only and remains unmodified during inspection.
        let mmap = unsafe { Mmap::map(&file)? };
        Ok(Self { mmap })
    }

    /// Borrow parsed `SafeTensors` views directly from the mapped bytes.
    pub fn tensors(&self) -> Result<SafeTensors<'_>, SchlierenError> {
        Ok(SafeTensors::deserialize(&self.mmap)?)
    }
}

/// Checkpoint storage layout discovered on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CheckpointKind {
    /// Single `.safetensors` file (e.g. `model.safetensors`).
    SingleFile,
    /// Multi-shard checkpoint indexed by `model.safetensors.index.json`.
    ShardedCheckpoint,
    /// PEFT LoRA / DoRA adapter (`adapter_model.safetensors` + optional `adapter_config.json`).
    LoraAdapter,
    /// TinyLoRA scalar-vector adapter (`tinylora.json`).
    TinyLora,
    /// Pure-Rust memory-mapped GGUF v2/v3 file (`.gguf`).
    GgufFile,
}

/// Parsed TinyLoRA vector payload from `tinylora.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TinyLoraPayload {
    /// Learnable projection coefficient vector `v`.
    pub v: Vec<f64>,
}

/// Parsed PEFT LoRA adapter hyperparameters from `adapter_config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraConfig {
    /// LoRA rank `r`.
    #[serde(default)]
    pub r: usize,
    /// LoRA scaling numerator `lora_alpha`.
    #[serde(default)]
    pub lora_alpha: f64,
    /// Whether Rank-Stabilized LoRA (`lora_alpha / sqrt(r)`) is enabled.
    #[serde(default)]
    pub use_rslora: bool,
    /// Optional target module list.
    #[serde(default)]
    pub target_modules: Vec<String>,
    /// Optional base model identifier recorded in `adapter_config.json`.
    #[serde(default)]
    pub base_model_name_or_path: Option<String>,
}

impl LoraConfig {
    /// Compute the effective LoRA scaling factor (`lora_alpha / r` or `lora_alpha / sqrt(r)`).
    pub fn scale(&self) -> f64 {
        if self.r == 0 {
            return 1.0;
        }
        let r_f = self.r as f64;
        if self.use_rslora {
            self.lora_alpha / r_f.sqrt()
        } else {
            self.lora_alpha / r_f
        }
    }
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndexFile {
    weight_map: BTreeMap<String, String>,
}

/// Indexed view over a single-file, sharded, or LoRA `safetensors` checkpoint.
#[derive(Debug, Clone)]
pub struct CheckpointIndex {
    /// Canonical display label / root path.
    pub root_path: PathBuf,
    /// Discovered checkpoint kind.
    pub kind: CheckpointKind,
    /// Optional HuggingFace `config.json` parsed value.
    pub config_json: Option<serde_json::Value>,
    /// Optional LoRA `adapter_config.json` metadata.
    pub lora_config: Option<LoraConfig>,
    /// Optional TinyLoRA payload when `kind == CheckpointKind::TinyLora`.
    pub tinylora: Option<TinyLoraPayload>,
    /// Mapping from tensor name to the shard path holding that tensor.
    pub tensor_to_shard: BTreeMap<String, PathBuf>,
    /// Mapping from tensor name to shape.
    pub tensor_shapes: BTreeMap<String, Vec<usize>>,
    /// Sorted unique shard paths.
    pub shard_paths: Vec<PathBuf>,
    /// Detected pre-quantized checkpoint format (`mxfp4` or `modelopt`), if any.
    pub quant_scheme: Option<String>,
}

/// Detect pre-quantized checkpoint layout (`mxfp4` or `modelopt`) from tensor names and config.
pub fn detect_quant_scheme<I, S>(
    tensor_names: I,
    config_json: Option<&serde_json::Value>,
) -> Option<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut has_mxfp4_blocks = false;
    let mut has_mxfp4_scales = false;
    let mut has_modelopt = false;

    for name in tensor_names {
        let n = name.as_ref();
        if n.ends_with(".blocks") {
            has_mxfp4_blocks = true;
        }
        if n.ends_with(".scales") {
            has_mxfp4_scales = true;
        }
        if n.contains("_quantizer") || n.ends_with("_amax") || n.contains("._amax") {
            has_modelopt = true;
        }
    }

    if has_mxfp4_blocks && has_mxfp4_scales {
        return Some("mxfp4".to_string());
    }
    if has_modelopt {
        return Some("modelopt".to_string());
    }
    if has_mxfp4_blocks || has_mxfp4_scales {
        return Some("mxfp4".to_string());
    }
    if let Some(method) = config_json
        .and_then(|c| c.get("quantization_config"))
        .and_then(|q| q.get("quant_method"))
        .and_then(|v| v.as_str())
        && matches!(method, "mxfp4" | "modelopt")
    {
        return Some(method.to_string());
    }
    None
}

fn validate_relative_shard_name(rel: &str) -> Result<(), SchlierenError> {
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(SchlierenError::InvalidInput(format!(
            "shard path in index must be relative: '{rel}'"
        )));
    }
    for comp in p.components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(SchlierenError::InvalidInput(format!(
                "invalid shard path traversal in index: '{rel}'"
            )));
        }
    }
    Ok(())
}

impl CheckpointIndex {
    /// Discover and index a `safetensors` file, checkpoint directory, or LoRA adapter directory.
    pub fn open(path: &Path) -> Result<Self, SchlierenError> {
        if path.is_file() {
            if path.extension().and_then(|e| e.to_str()) == Some("gguf") {
                return Self::from_gguf(path.to_path_buf(), path);
            }
            let is_lora = path
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n == "adapter_model.safetensors");
            let kind = if is_lora {
                CheckpointKind::LoraAdapter
            } else {
                CheckpointKind::SingleFile
            };
            let lora_config = if is_lora {
                path.parent()
                    .map(|p| p.join("adapter_config.json"))
                    .filter(|p| p.is_file())
                    .map(|p| -> Result<LoraConfig, SchlierenError> {
                        Ok(serde_json::from_slice(&fs::read(p)?)?)
                    })
                    .transpose()?
            } else {
                None
            };
            let config_json = path
                .parent()
                .map(|p| p.join("config.json"))
                .filter(|p| p.is_file())
                .map(|p| -> Result<serde_json::Value, SchlierenError> {
                    Ok(serde_json::from_slice(&fs::read(p)?)?)
                })
                .transpose()?;
            return Self::from_shards(
                path.to_path_buf(),
                kind,
                config_json,
                lora_config,
                vec![path.to_path_buf()],
                None,
            );
        }

        if !path.is_dir() {
            return Err(SchlierenError::NotFound(format!(
                "checkpoint path not found: {}",
                path.display()
            )));
        }

        let config_path = path.join("config.json");
        let config_json = if config_path.is_file() {
            Some(serde_json::from_slice(&fs::read(&config_path)?)?)
        } else {
            None
        };

        let tinylora_file = path.join("tinylora.json");
        if tinylora_file.is_file() {
            let payload: TinyLoraPayload = serde_json::from_slice(&fs::read(&tinylora_file)?)?;
            return Ok(Self {
                root_path: path.to_path_buf(),
                kind: CheckpointKind::TinyLora,
                config_json,
                lora_config: None,
                tinylora: Some(payload),
                tensor_to_shard: BTreeMap::new(),
                tensor_shapes: BTreeMap::new(),
                shard_paths: Vec::new(),
                quant_scheme: None,
            });
        }

        let adapter_file = path.join("adapter_model.safetensors");
        if adapter_file.is_file() {
            let adapter_cfg_path = path.join("adapter_config.json");
            let lora_config = if adapter_cfg_path.is_file() {
                Some(serde_json::from_slice(&fs::read(&adapter_cfg_path)?)?)
            } else {
                None
            };
            return Self::from_shards(
                path.to_path_buf(),
                CheckpointKind::LoraAdapter,
                config_json,
                lora_config,
                vec![adapter_file],
                None,
            );
        }

        let index_file = path.join("model.safetensors.index.json");
        if index_file.is_file() {
            let index: SafetensorsIndexFile = serde_json::from_slice(&fs::read(&index_file)?)?;
            if index.weight_map.is_empty() {
                return Err(SchlierenError::InvalidInput(format!(
                    "empty weight_map in {}",
                    index_file.display()
                )));
            }
            let mut explicit_map = BTreeMap::new();
            let mut unique_shards = BTreeMap::<PathBuf, ()>::new();
            for (tensor, shard_rel) in index.weight_map {
                validate_relative_shard_name(&shard_rel)?;
                let shard_path = path.join(&shard_rel);
                if !shard_path.is_file() {
                    return Err(SchlierenError::NotFound(format!(
                        "indexed shard missing: {}",
                        shard_path.display()
                    )));
                }
                unique_shards.insert(shard_path.clone(), ());
                explicit_map.insert(tensor, shard_path);
            }
            let shards: Vec<PathBuf> = unique_shards.into_keys().collect();
            return Self::from_shards(
                path.to_path_buf(),
                CheckpointKind::ShardedCheckpoint,
                config_json,
                None,
                shards,
                Some(explicit_map),
            );
        }

        let single_file = path.join("model.safetensors");
        if single_file.is_file() {
            return Self::from_shards(
                path.to_path_buf(),
                CheckpointKind::SingleFile,
                config_json,
                None,
                vec![single_file],
                None,
            );
        }

        let mut discovered = Vec::new();
        let mut discovered_gguf = Vec::new();
        for entry in fs::read_dir(path)? {
            let p = entry?.path();
            if p.is_file() {
                match p.extension().and_then(|e| e.to_str()) {
                    Some("safetensors") => discovered.push(p),
                    Some("gguf") => discovered_gguf.push(p),
                    _ => {}
                }
            }
        }
        discovered.sort();
        discovered_gguf.sort();
        if discovered.is_empty() {
            if let Some(gguf_path) = discovered_gguf.into_iter().next() {
                return Self::from_gguf(path.to_path_buf(), &gguf_path);
            }
            return Err(SchlierenError::NotFound(format!(
                "no .safetensors or .gguf files found in {}",
                path.display()
            )));
        }
        let kind = if discovered.len() == 1 {
            CheckpointKind::SingleFile
        } else {
            CheckpointKind::ShardedCheckpoint
        };
        Self::from_shards(
            path.to_path_buf(),
            kind,
            config_json,
            None,
            discovered,
            None,
        )
    }

    fn from_gguf(root_path: PathBuf, gguf_path: &Path) -> Result<Self, SchlierenError> {
        let gguf = GgufFile::open(gguf_path)?;
        let mut tensor_to_shard = BTreeMap::new();
        let mut tensor_shapes = BTreeMap::new();
        for (name, info) in &gguf.tensors {
            tensor_shapes.insert(name.clone(), info.shape.clone());
            tensor_to_shard.insert(name.clone(), gguf_path.to_path_buf());
        }
        Ok(Self {
            root_path,
            kind: CheckpointKind::GgufFile,
            config_json: gguf.metadata.config_json,
            lora_config: None,
            tinylora: None,
            tensor_to_shard,
            tensor_shapes,
            shard_paths: vec![gguf_path.to_path_buf()],
            quant_scheme: None,
        })
    }

    fn from_shards(
        root_path: PathBuf,
        kind: CheckpointKind,
        config_json: Option<serde_json::Value>,
        lora_config: Option<LoraConfig>,
        shard_paths: Vec<PathBuf>,
        explicit_map: Option<BTreeMap<String, PathBuf>>,
    ) -> Result<Self, SchlierenError> {
        let mut tensor_to_shard = BTreeMap::new();
        let mut tensor_shapes = BTreeMap::new();

        for shard_path in &shard_paths {
            let shard = MmapShard::open(shard_path)?;
            let st = shard.tensors()?;
            for (name, view) in st.tensors() {
                if let Some(ref emap) = explicit_map
                    && let Some(expected_shard) = emap.get(&name)
                    && expected_shard != shard_path
                {
                    continue;
                }
                tensor_shapes.insert(name.clone(), view.shape().to_vec());
                tensor_to_shard.insert(name, shard_path.clone());
            }
        }

        if let Some(ref emap) = explicit_map {
            for name in emap.keys() {
                if !tensor_to_shard.contains_key(name) {
                    return Err(SchlierenError::NotFound(format!(
                        "tensor '{name}' listed in index but missing from shard"
                    )));
                }
            }
        }

        let quant_scheme = detect_quant_scheme(tensor_shapes.keys(), config_json.as_ref());

        Ok(Self {
            root_path,
            kind,
            config_json,
            lora_config,
            tinylora: None,
            tensor_to_shard,
            tensor_shapes,
            shard_paths,
            quant_scheme,
        })
    }

    /// Create a streaming reader that keeps at most one shard memory-mapped at a time.
    pub fn reader(&self) -> CheckpointReader<'_> {
        CheckpointReader {
            index: self,
            active_shard: None,
            active_gguf: None,
        }
    }
}

/// Streaming tensor reader holding at most one active `MmapShard` or `GgufFile`.
pub struct CheckpointReader<'a> {
    index: &'a CheckpointIndex,
    active_shard: Option<(PathBuf, MmapShard)>,
    active_gguf: Option<(PathBuf, GgufFile)>,
}

impl<'a> CheckpointReader<'a> {
    /// Decode a named tensor into finite `f64` values and return `(shape, values)`.
    pub fn read_tensor_f64(
        &mut self,
        name: &str,
    ) -> Result<(Vec<usize>, Vec<f64>), SchlierenError> {
        let shard_path = self
            .index
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| SchlierenError::NotFound(format!("missing tensor '{name}'")))?;

        if self.index.kind == CheckpointKind::GgufFile {
            self.active_shard = None;
            let needs_open = self
                .active_gguf
                .as_ref()
                .is_none_or(|(cached, _)| cached != shard_path);
            if needs_open {
                self.active_gguf = None;
                let gguf = GgufFile::open(shard_path)?;
                self.active_gguf = Some((shard_path.clone(), gguf));
            }
            let (_, gguf) = self
                .active_gguf
                .as_ref()
                .expect("active gguf just populated");
            return gguf.read_tensor_f64(name);
        }

        self.active_gguf = None;
        let needs_open = self
            .active_shard
            .as_ref()
            .is_none_or(|(cached, _)| cached != shard_path);
        if needs_open {
            // Drop previous shard mmap before opening the next one.
            self.active_shard = None;
            let shard = MmapShard::open(shard_path)?;
            self.active_shard = Some((shard_path.clone(), shard));
        }

        let (_, shard) = self
            .active_shard
            .as_ref()
            .expect("active shard just populated");
        let st = shard.tensors()?;
        let view = st.tensor(name)?;
        let shape = view.shape().to_vec();
        let vals = decode_tensor_f64(name, &view)?;
        Ok((shape, vals))
    }
}
