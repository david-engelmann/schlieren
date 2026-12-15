use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use crate::dtype::{bf16_to_f64, f16_to_f64};
use crate::error::SchlierenError;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;
const MAX_ARRAY_NESTING: usize = 4;

/// GGML tensor storage type codes supported by the pure-Rust GGUF reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GgmlType {
    /// IEEE-754 32-bit float (`type_id = 0`).
    F32,
    /// IEEE-754 16-bit float (`type_id = 1`).
    F16,
    /// GGML 4-bit block quantization, 32 weights per block (`type_id = 2`).
    Q4_0,
    /// GGML 8-bit block quantization, 32 weights per block (`type_id = 8`).
    Q8_0,
    /// Brain Float 16 (`type_id = 30`).
    Bf16,
}

impl GgmlType {
    fn from_id(id: u32, tensor: &str) -> Result<Self, SchlierenError> {
        match id {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            30 => Ok(Self::Bf16),
            _ => Err(SchlierenError::InvalidInput(format!(
                "unsupported GGUF tensor type id {id} for '{tensor}'"
            ))),
        }
    }

    /// Number of elements encoded per quantization block (`1` for unquantized dtypes).
    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q4_0 | Self::Q8_0 => 32,
        }
    }

    /// Encoded byte size per block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
        }
    }
}

/// Extracted metadata header from a GGUF v2/v3 file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufMetadata {
    /// Format version (`2` or `3`).
    pub version: u32,
    /// Number of tensors in the file.
    pub tensor_count: usize,
    /// Byte alignment for the tensor payload section.
    pub alignment: usize,
    /// `general.architecture` if present (e.g. `llama`, `qwen3`, `gemma`).
    pub architecture: Option<String>,
    /// `general.name` if present.
    pub model_name: Option<String>,
    /// `general.file_type` if present.
    pub file_type: Option<u64>,
    /// Synthesized HuggingFace-style config JSON derived from GGUF KV entries.
    pub config_json: Option<serde_json::Value>,
}

/// Parsed descriptor for a tensor inside a GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    /// Tensor name.
    pub name: String,
    /// Tensor shape in row-major (`[outer, ..., inner]`) order.
    pub shape: Vec<usize>,
    /// GGML storage type.
    pub ggml_type: GgmlType,
    /// Byte offset relative to the start of the tensor data section.
    pub offset: usize,
    /// Total encoded byte length in the mapped payload.
    pub byte_len: usize,
}

/// Zero-copy memory-mapped GGUF v2/v3 reader.
pub struct GgufFile {
    mmap: Mmap,
    /// Parsed header metadata.
    pub metadata: GgufMetadata,
    /// Byte offset in `mmap` where the tensor payload section starts.
    pub data_offset: usize,
    /// Tensor descriptors keyed by tensor name.
    pub tensors: BTreeMap<String, GgufTensorInfo>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], SchlierenError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| SchlierenError::InvalidInput("GGUF cursor overflow".into()))?;
        if end > self.buf.len() {
            return Err(SchlierenError::InvalidInput(
                "unexpected EOF while parsing GGUF header".into(),
            ));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, SchlierenError> {
        Ok(self.take(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8, SchlierenError> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16, SchlierenError> {
        let b: [u8; 2] = self.take(2)?.try_into().expect("2-byte slice");
        Ok(u16::from_le_bytes(b))
    }

    fn read_i16(&mut self) -> Result<i16, SchlierenError> {
        let b: [u8; 2] = self.take(2)?.try_into().expect("2-byte slice");
        Ok(i16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32, SchlierenError> {
        let b: [u8; 4] = self.take(4)?.try_into().expect("4-byte slice");
        Ok(u32::from_le_bytes(b))
    }

    fn read_i32(&mut self) -> Result<i32, SchlierenError> {
        let b: [u8; 4] = self.take(4)?.try_into().expect("4-byte slice");
        Ok(i32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, SchlierenError> {
        let b: [u8; 8] = self.take(8)?.try_into().expect("8-byte slice");
        Ok(u64::from_le_bytes(b))
    }

    fn read_i64(&mut self) -> Result<i64, SchlierenError> {
        let b: [u8; 8] = self.take(8)?.try_into().expect("8-byte slice");
        Ok(i64::from_le_bytes(b))
    }

    fn read_f32(&mut self) -> Result<f32, SchlierenError> {
        let b: [u8; 4] = self.take(4)?.try_into().expect("4-byte slice");
        Ok(f32::from_le_bytes(b))
    }

    fn read_f64(&mut self) -> Result<f64, SchlierenError> {
        let b: [u8; 8] = self.take(8)?.try_into().expect("8-byte slice");
        Ok(f64::from_le_bytes(b))
    }

    fn read_string(&mut self) -> Result<String, SchlierenError> {
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| SchlierenError::InvalidInput("GGUF string length overflow".into()))?;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|e| SchlierenError::InvalidInput(format!("invalid UTF-8 in GGUF: {e}")))
    }
}

#[derive(Debug, Clone)]
enum KvValue {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    ArrayLen(usize),
}

fn read_kv_value(
    cur: &mut Cursor<'_>,
    value_type: u32,
    depth: usize,
) -> Result<KvValue, SchlierenError> {
    match value_type {
        0 => Ok(KvValue::Uint(u64::from(cur.read_u8()?))),
        1 => Ok(KvValue::Int(i64::from(cur.read_i8()?))),
        2 => Ok(KvValue::Uint(u64::from(cur.read_u16()?))),
        3 => Ok(KvValue::Int(i64::from(cur.read_i16()?))),
        4 => Ok(KvValue::Uint(u64::from(cur.read_u32()?))),
        5 => Ok(KvValue::Int(i64::from(cur.read_i32()?))),
        6 => Ok(KvValue::Float(f64::from(cur.read_f32()?))),
        7 => Ok(KvValue::Bool(cur.read_u8()? != 0)),
        8 => Ok(KvValue::Str(cur.read_string()?)),
        9 => {
            if depth >= MAX_ARRAY_NESTING {
                return Err(SchlierenError::InvalidInput(
                    "excessive GGUF array nesting depth".into(),
                ));
            }
            let elem_type = cur.read_u32()?;
            let len_u64 = cur.read_u64()?;
            let len = usize::try_from(len_u64)
                .map_err(|_| SchlierenError::InvalidInput("GGUF array length overflow".into()))?;
            if cur.pos.saturating_add(len) > cur.buf.len() {
                return Err(SchlierenError::InvalidInput(
                    "GGUF array count exceeds remaining file length".into(),
                ));
            }
            for _ in 0..len {
                let _ = read_kv_value(cur, elem_type, depth + 1)?;
            }
            Ok(KvValue::ArrayLen(len))
        }
        10 => Ok(KvValue::Uint(cur.read_u64()?)),
        11 => Ok(KvValue::Int(cur.read_i64()?)),
        12 => Ok(KvValue::Float(cur.read_f64()?)),
        other => Err(SchlierenError::InvalidInput(format!(
            "unknown GGUF metadata value type {other}"
        ))),
    }
}

fn kv_as_u64(val: &KvValue) -> Option<u64> {
    match val {
        KvValue::Uint(v) => Some(*v),
        KvValue::Int(v) if *v >= 0 => Some(*v as u64),
        _ => None,
    }
}

fn align_up(offset: usize, alignment: usize) -> Result<usize, SchlierenError> {
    let rem = offset % alignment;
    if rem == 0 {
        return Ok(offset);
    }
    offset
        .checked_add(alignment - rem)
        .ok_or_else(|| SchlierenError::InvalidInput("GGUF alignment offset overflow".into()))
}

fn synthesize_config_json(
    arch: Option<&str>,
    kvs: &BTreeMap<String, KvValue>,
) -> Option<serde_json::Value> {
    let arch_name = arch?;
    let mut obj = serde_json::Map::new();
    obj.insert(
        "model_type".to_string(),
        serde_json::Value::String(arch_name.to_string()),
    );
    obj.insert(
        "architectures".to_string(),
        serde_json::Value::Array(vec![serde_json::Value::String(arch_name.to_string())]),
    );
    let mappings = [
        ("block_count", "num_hidden_layers"),
        ("embedding_length", "hidden_size"),
        ("attention.head_count", "num_attention_heads"),
        ("attention.head_count_kv", "num_key_value_heads"),
        ("feed_forward_length", "intermediate_size"),
        ("context_length", "max_position_embeddings"),
        ("vocab_size", "vocab_size"),
    ];
    for (suffix, hf_key) in mappings {
        let full_key = format!("{arch_name}.{suffix}");
        if let Some(v) = kvs.get(&full_key).and_then(kv_as_u64) {
            obj.insert(hf_key.to_string(), serde_json::json!(v));
        }
    }
    for (suffix, hf_key) in [
        ("attention.layer_norm_rms_epsilon", "rms_norm_eps"),
        ("rope.freq_base", "rope_theta"),
    ] {
        let full_key = format!("{arch_name}.{suffix}");
        if let Some(KvValue::Float(v)) = kvs.get(&full_key) {
            obj.insert(hf_key.to_string(), serde_json::json!(v));
        }
    }
    if let Some(KvValue::Bool(tied)) = kvs.get(&format!("{arch_name}.tie_word_embeddings")) {
        obj.insert("tie_word_embeddings".to_string(), serde_json::json!(tied));
    }
    if let Some(KvValue::Uint(ft)) = kvs.get("general.file_type") {
        obj.insert("gguf_file_type".to_string(), serde_json::json!(ft));
    }
    if let Some(KvValue::ArrayLen(vocab)) = kvs.get("tokenizer.ggml.tokens") {
        obj.entry("vocab_size".to_string())
            .or_insert_with(|| serde_json::json!(vocab));
    }
    Some(serde_json::Value::Object(obj))
}

impl GgufFile {
    /// Open and parse a GGUF v2 or v3 checkpoint via zero-copy read-only mmap.
    pub fn open(path: &Path) -> Result<Self, SchlierenError> {
        let file = File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(SchlierenError::InvalidInput(format!(
                "GGUF path is not a regular file: {}",
                path.display()
            )));
        }
        // SAFETY: The GGUF file is opened read-only and remains unmodified during parsing.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::parse_mmap(mmap)
    }

    fn parse_mmap(mmap: Mmap) -> Result<Self, SchlierenError> {
        let mut cur = Cursor::new(&mmap);
        let magic = cur.take(4)?;
        if magic != GGUF_MAGIC {
            return Err(SchlierenError::InvalidInput(
                "invalid GGUF magic header (expected 'GGUF')".into(),
            ));
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(SchlierenError::InvalidInput(format!(
                "unsupported GGUF version {version} (supported: 2, 3)"
            )));
        }

        let tensor_count_u64 = cur.read_u64()?;
        let tensor_count = usize::try_from(tensor_count_u64)
            .map_err(|_| SchlierenError::InvalidInput("GGUF tensor_count overflow".into()))?;
        let kv_count_u64 = cur.read_u64()?;
        let kv_count = usize::try_from(kv_count_u64)
            .map_err(|_| SchlierenError::InvalidInput("GGUF metadata_kv_count overflow".into()))?;

        if cur.pos.saturating_add(kv_count) > cur.buf.len() {
            return Err(SchlierenError::InvalidInput(
                "GGUF metadata_kv_count exceeds file bounds".into(),
            ));
        }

        let mut kvs = BTreeMap::new();
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            let val = read_kv_value(&mut cur, vtype, 0)?;
            kvs.insert(key, val);
        }

        let alignment = match kvs.get("general.alignment").and_then(kv_as_u64) {
            Some(a) if a > 0 => usize::try_from(a)
                .map_err(|_| SchlierenError::InvalidInput("GGUF alignment overflow".into()))?,
            Some(_) => {
                return Err(SchlierenError::InvalidInput(
                    "GGUF general.alignment must be positive".into(),
                ));
            }
            None => DEFAULT_ALIGNMENT,
        };

        let architecture = match kvs.get("general.architecture") {
            Some(KvValue::Str(s)) => Some(s.clone()),
            _ => None,
        };
        let model_name = match kvs.get("general.name") {
            Some(KvValue::Str(s)) => Some(s.clone()),
            _ => None,
        };
        let file_type = kvs.get("general.file_type").and_then(kv_as_u64);
        let config_json = synthesize_config_json(architecture.as_deref(), &kvs);

        if cur.pos.saturating_add(tensor_count) > cur.buf.len() {
            return Err(SchlierenError::InvalidInput(
                "GGUF tensor_count exceeds file bounds".into(),
            ));
        }

        let mut raw_infos = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = usize::try_from(cur.read_u32()?)
                .map_err(|_| SchlierenError::InvalidInput("GGUF n_dims overflow".into()))?;
            if n_dims > 8 {
                return Err(SchlierenError::InvalidInput(format!(
                    "GGUF tensor '{name}' has unsupported rank {n_dims}"
                )));
            }
            let mut ggml_dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let d = usize::try_from(cur.read_u64()?).map_err(|_| {
                    SchlierenError::InvalidInput(format!("GGUF dimension overflow in '{name}'"))
                })?;
                ggml_dims.push(d);
            }
            // GGUF stores dimensions inner-first [ne0, ne1, ...]; reverse to match
            // row-major [..., ne1, ne0] tensor shapes used across safetensors checkpoints.
            let shape: Vec<usize> = ggml_dims.into_iter().rev().collect();
            let elem_count = shape.iter().try_fold(1_usize, |acc, &d| {
                acc.checked_mul(d).ok_or_else(|| {
                    SchlierenError::InvalidInput(format!("GGUF element count overflow in '{name}'"))
                })
            })?;
            let ggml_type = GgmlType::from_id(cur.read_u32()?, &name)?;
            let offset = usize::try_from(cur.read_u64()?).map_err(|_| {
                SchlierenError::InvalidInput(format!("GGUF tensor offset overflow in '{name}'"))
            })?;
            let bs = ggml_type.block_size();
            if bs > 1 && !elem_count.is_multiple_of(bs) {
                return Err(SchlierenError::InvalidInput(format!(
                    "GGUF quantized tensor '{name}' element count {elem_count} is not divisible by block size {bs}"
                )));
            }
            let num_blocks = elem_count / bs;
            let byte_len = num_blocks
                .checked_mul(ggml_type.block_bytes())
                .ok_or_else(|| {
                    SchlierenError::InvalidInput(format!("GGUF byte length overflow in '{name}'"))
                })?;
            raw_infos.push(GgufTensorInfo {
                name,
                shape,
                ggml_type,
                offset,
                byte_len,
            });
        }

        let data_offset = align_up(cur.pos, alignment)?;
        if data_offset > mmap.len() {
            return Err(SchlierenError::InvalidInput(
                "GGUF tensor data offset exceeds file size".into(),
            ));
        }

        let mut tensors = BTreeMap::new();
        for info in raw_infos {
            let abs_start = data_offset.checked_add(info.offset).ok_or_else(|| {
                SchlierenError::InvalidInput(format!(
                    "GGUF offset overflow for tensor '{}'",
                    info.name
                ))
            })?;
            let abs_end = abs_start.checked_add(info.byte_len).ok_or_else(|| {
                SchlierenError::InvalidInput(format!(
                    "GGUF end offset overflow for tensor '{}'",
                    info.name
                ))
            })?;
            if abs_end > mmap.len() {
                return Err(SchlierenError::InvalidInput(format!(
                    "GGUF tensor '{}' payload exceeds file size",
                    info.name
                )));
            }
            tensors.insert(info.name.clone(), info);
        }

        Ok(Self {
            mmap,
            metadata: GgufMetadata {
                version,
                tensor_count: tensors.len(),
                alignment,
                architecture,
                model_name,
                file_type,
                config_json,
            },
            data_offset,
            tensors,
        })
    }

    /// Decode a named GGUF tensor into finite row-major `f64` values and return `(shape, values)`.
    pub fn read_tensor_f64(&self, name: &str) -> Result<(Vec<usize>, Vec<f64>), SchlierenError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| SchlierenError::NotFound(format!("missing GGUF tensor '{name}'")))?;
        let start = self.data_offset + info.offset;
        let bytes = &self.mmap[start..start + info.byte_len];
        let vals = decode_gguf_bytes(name, info.ggml_type, bytes)?;
        Ok((info.shape.clone(), vals))
    }
}

/// Decode raw GGUF tensor payload bytes into validated finite `f64` values.
pub fn decode_gguf_bytes(
    tensor: &str,
    ggml_type: GgmlType,
    bytes: &[u8],
) -> Result<Vec<f64>, SchlierenError> {
    let mut out = match ggml_type {
        GgmlType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f64::from(f32::from_le_bytes(*c)))
            .collect::<Vec<_>>(),
        GgmlType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f64(u16::from_le_bytes(*c)))
            .collect::<Vec<_>>(),
        GgmlType::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16_to_f64(u16::from_le_bytes(*c)))
            .collect::<Vec<_>>(),
        GgmlType::Q4_0 => {
            let mut vals = Vec::with_capacity((bytes.len() / 18) * 32);
            for block in bytes.as_chunks::<18>().0 {
                let d = f16_to_f64(u16::from_le_bytes([block[0], block[1]]));
                let qs = &block[2..18];
                let mut tmp = [0.0_f64; 32];
                for (j, &q) in qs.iter().enumerate() {
                    let lo = i32::from(q & 0x0F) - 8;
                    let hi = i32::from(q >> 4) - 8;
                    tmp[j] = d * f64::from(lo);
                    tmp[j + 16] = d * f64::from(hi);
                }
                vals.extend_from_slice(&tmp);
            }
            vals
        }
        GgmlType::Q8_0 => {
            let mut vals = Vec::with_capacity((bytes.len() / 34) * 32);
            for block in bytes.as_chunks::<34>().0 {
                let d = f16_to_f64(u16::from_le_bytes([block[0], block[1]]));
                for &q in &block[2..34] {
                    vals.push(d * f64::from(q as i8));
                }
            }
            vals
        }
    };

    for (index, &v) in out.iter().enumerate() {
        if !v.is_finite() {
            return Err(SchlierenError::NonFiniteWeight {
                tensor: tensor.to_string(),
                index,
            });
        }
    }
    let _ = &mut out;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    fn f64_to_f16_bits(val: f32) -> u16 {
        // Exact encoding for common powers-of-two / small integers used in unit tests.
        let bits = val.to_bits();
        let sign = ((bits >> 31) & 1) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x7F_FFFF;
        if exp == 0 {
            return sign << 15;
        }
        let f16_exp = (exp - 127 + 15) as u16;
        let f16_mant = (mant >> 13) as u16;
        (sign << 15) | (f16_exp << 10) | f16_mant
    }

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parses_gguf_v3_with_f32_q4_0_and_q8_0() {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3_u32.to_le_bytes());
        hdr.extend_from_slice(&3_u64.to_le_bytes()); // 3 tensors
        hdr.extend_from_slice(&2_u64.to_le_bytes()); // 2 kv entries

        // kv 0: general.architecture = "llama"
        push_gguf_str(&mut hdr, "general.architecture");
        hdr.extend_from_slice(&8_u32.to_le_bytes());
        push_gguf_str(&mut hdr, "llama");

        // kv 1: llama.block_count = 4
        push_gguf_str(&mut hdr, "llama.block_count");
        hdr.extend_from_slice(&4_u32.to_le_bytes());
        hdr.extend_from_slice(&4_u32.to_le_bytes());

        // Tensor 0: F32 [2, 2] -> ggml dims [2, 2]
        let t0_bytes: Vec<u8> = [1.0_f32, -2.5, 3.0, 4.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        push_gguf_str(&mut hdr, "blk.0.attn_norm.weight");
        hdr.extend_from_slice(&2_u32.to_le_bytes());
        hdr.extend_from_slice(&2_u64.to_le_bytes());
        hdr.extend_from_slice(&2_u64.to_le_bytes());
        hdr.extend_from_slice(&0_u32.to_le_bytes()); // F32
        hdr.extend_from_slice(&0_u64.to_le_bytes()); // offset 0

        // Tensor 1: Q4_0 [1, 32] -> ggml dims [32, 1]
        let t1_offset = align_up(t0_bytes.len(), 32).unwrap();
        let mut t1_bytes = Vec::new();
        t1_bytes.extend_from_slice(&f64_to_f16_bits(0.5).to_le_bytes());
        for j in 0..16_u8 {
            // low nibble = 9 (+1), high nibble = 6 (-2)
            let _ = j;
            t1_bytes.push((6_u8 << 4) | 9_u8);
        }
        push_gguf_str(&mut hdr, "blk.0.attn_q.weight");
        hdr.extend_from_slice(&2_u32.to_le_bytes());
        hdr.extend_from_slice(&32_u64.to_le_bytes());
        hdr.extend_from_slice(&1_u64.to_le_bytes());
        hdr.extend_from_slice(&2_u32.to_le_bytes()); // Q4_0
        hdr.extend_from_slice(&(t1_offset as u64).to_le_bytes());

        // Tensor 2: Q8_0 [32]
        let t2_offset = align_up(t1_offset + t1_bytes.len(), 32).unwrap();
        let mut t2_bytes = Vec::new();
        t2_bytes.extend_from_slice(&f64_to_f16_bits(0.25).to_le_bytes());
        for j in 0..32_i8 {
            t2_bytes.push((j - 16) as u8);
        }
        push_gguf_str(&mut hdr, "blk.0.ffn_gate.weight");
        hdr.extend_from_slice(&1_u32.to_le_bytes());
        hdr.extend_from_slice(&32_u64.to_le_bytes());
        hdr.extend_from_slice(&8_u32.to_le_bytes()); // Q8_0
        hdr.extend_from_slice(&(t2_offset as u64).to_le_bytes());

        let data_start = align_up(hdr.len(), 32).unwrap();
        hdr.resize(data_start + t2_offset + t2_bytes.len(), 0);
        hdr[data_start..data_start + t0_bytes.len()].copy_from_slice(&t0_bytes);
        hdr[data_start + t1_offset..data_start + t1_offset + t1_bytes.len()]
            .copy_from_slice(&t1_bytes);
        hdr[data_start + t2_offset..data_start + t2_offset + t2_bytes.len()]
            .copy_from_slice(&t2_bytes);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&hdr).unwrap();
        tmp.flush().unwrap();

        let gguf = GgufFile::open(tmp.path()).unwrap();
        assert_eq!(gguf.metadata.version, 3);
        assert_eq!(gguf.metadata.architecture.as_deref(), Some("llama"));
        assert_eq!(gguf.metadata.tensor_count, 3);

        let (s0, v0) = gguf.read_tensor_f64("blk.0.attn_norm.weight").unwrap();
        assert_eq!(s0, vec![2, 2]);
        assert_eq!(v0, vec![1.0, -2.5, 3.0, 4.5]);

        let (s1, v1) = gguf.read_tensor_f64("blk.0.attn_q.weight").unwrap();
        assert_eq!(s1, vec![1, 32]);
        for j in 0..16 {
            assert!((v1[j] - 0.5).abs() < 1e-12);
            assert!((v1[j + 16] - (-1.0)).abs() < 1e-12);
        }

        let (s2, v2) = gguf.read_tensor_f64("blk.0.ffn_gate.weight").unwrap();
        assert_eq!(s2, vec![32]);
        assert!((v2[0] - (-4.0)).abs() < 1e-12);
        assert!((v2[31] - 3.75).abs() < 1e-12);
    }

    #[test]
    fn rejects_invalid_gguf_magic() {
        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(b"BAD!").unwrap();
        tmp.flush().unwrap();
        let err = GgufFile::open(tmp.path()).err().unwrap();
        assert!(err.to_string().contains("magic"));
    }
}
