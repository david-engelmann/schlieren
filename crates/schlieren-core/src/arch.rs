use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::SchlierenError;

/// Homogeneous layer group signature inside a transformer or hybrid checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerGroupSpec {
    /// Human-readable group name (e.g. `gqa`, `gated_deltanet`, `global_k_eq_v_attention`).
    pub name: String,
    /// Number of layers belonging to this group.
    pub count: usize,
    /// Attention/mixer kernel type (`gqa`, `Qwen3_5GatedDeltaNet`, `full_attention`, `full_attention_k_eq_v`, `sliding_attention`).
    pub attention_type: String,
    /// Number of query heads.
    pub num_q_heads: usize,
    /// Number of key/value heads.
    pub num_kv_heads: usize,
    /// Per-head dimension `d_k`.
    pub head_dim: usize,
    /// Whether `v_proj` exists as an independent projection (`false` for `Gemma 4` `k_eq_v`).
    pub has_v_proj: bool,
    /// Whether `q_proj` is double-width interleaved `(Q, Gate)`.
    pub has_double_width_gated_q: bool,
    /// Gauge symmetry group (`GL(d_k)xGL(d_v)xS_H`, `O(d_k)`, `split_q_gate_GL(d_k)`, `S_512`).
    pub symmetry_group: String,
    /// Sliding attention window size when applicable.
    pub window_size: Option<usize>,
    /// Partial RoPE rotary dimension count when applicable.
    pub partial_rope_dims: Option<usize>,
    /// Explicit zero-based layer indices belonging to this group (supports interleaved hybrids).
    #[serde(default)]
    pub layer_indices: Vec<usize>,
}

/// Architecture profile for an open-weight checkpoint (inferred or preset).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchitectureProfile {
    /// Model identifier or detected family name.
    pub model_id: String,
    /// Model family tag (`qwen3`, `qwen3.8`, `gemma4`, `llama`, `deepseek`, `inkling2_loop`, `gpt_oss`, or `generic`).
    pub model_family: String,
    /// Optional SPDX license string when known.
    pub license: Option<String>,
    /// Total transformer/hybrid layer count.
    pub num_layers: usize,
    /// Residual stream hidden dimension.
    pub hidden_dim: usize,
    /// MLP intermediate dimension (`0` if unknown).
    pub ffn_dim: usize,
    /// Vocabulary size (`0` if unknown).
    pub vocab_size: usize,
    /// Whether input embeddings and `lm_head` are tied.
    pub tied_embeddings: bool,
    /// Normalization scheme (`per_head_qk_rmsnorm`, `zero_centered_one_plus_w_rmsnorm`, `rmsnorm`, etc.).
    pub norm_type: String,
    /// MLP activation (`SwiGLU`, `GeGLU`, etc.).
    pub activation: String,
    /// Optional final logit softcap value.
    pub logit_softcap: Option<f64>,
    /// Homogeneous layer group specs summing to `num_layers` when known.
    pub layer_groups: Vec<LayerGroupSpec>,
    /// Source of detection (`config+tensors`, `tensors_only`, or `preset`).
    pub detection_source: String,
}

/// Built-in open architecture reference presets (interoperable with `ModelArchSpec` schemas).
pub fn all_arch_presets() -> Vec<ArchitectureProfile> {
    vec![
        ArchitectureProfile {
            model_id: "Qwen/Qwen3-0.6B".to_string(),
            model_family: "qwen3".to_string(),
            license: Some("Apache-2.0".to_string()),
            num_layers: 28,
            hidden_dim: 1024,
            ffn_dim: 3072,
            vocab_size: 151_936,
            tied_embeddings: true,
            norm_type: "per_head_qk_rmsnorm".to_string(),
            activation: "SwiGLU".to_string(),
            logit_softcap: None,
            layer_groups: vec![LayerGroupSpec {
                name: "gqa".to_string(),
                count: 28,
                attention_type: "gqa".to_string(),
                num_q_heads: 16,
                num_kv_heads: 8,
                head_dim: 128,
                has_v_proj: true,
                has_double_width_gated_q: false,
                symmetry_group: "GL(d_k)xGL(d_v)xS_H".to_string(),
                window_size: None,
                partial_rope_dims: None,
                layer_indices: (0..28).collect(),
            }],
            detection_source: "preset".to_string(),
        },
        ArchitectureProfile {
            model_id: "Qwen/Qwen3-1.7B".to_string(),
            model_family: "qwen3".to_string(),
            license: Some("Apache-2.0".to_string()),
            num_layers: 28,
            hidden_dim: 2048,
            ffn_dim: 6144,
            vocab_size: 151_936,
            tied_embeddings: true,
            norm_type: "per_head_qk_rmsnorm".to_string(),
            activation: "SwiGLU".to_string(),
            logit_softcap: None,
            layer_groups: vec![LayerGroupSpec {
                name: "gqa".to_string(),
                count: 28,
                attention_type: "gqa".to_string(),
                num_q_heads: 16,
                num_kv_heads: 8,
                head_dim: 128,
                has_v_proj: true,
                has_double_width_gated_q: false,
                symmetry_group: "GL(d_k)xGL(d_v)xS_H".to_string(),
                window_size: None,
                partial_rope_dims: None,
                layer_indices: (0..28).collect(),
            }],
            detection_source: "preset".to_string(),
        },
        ArchitectureProfile {
            model_id: "Qwen/Qwen3-8B".to_string(),
            model_family: "qwen3".to_string(),
            license: Some("Apache-2.0".to_string()),
            num_layers: 36,
            hidden_dim: 4096,
            ffn_dim: 12288,
            vocab_size: 151_936,
            tied_embeddings: false,
            norm_type: "per_head_qk_rmsnorm".to_string(),
            activation: "SwiGLU".to_string(),
            logit_softcap: None,
            layer_groups: vec![LayerGroupSpec {
                name: "gqa".to_string(),
                count: 36,
                attention_type: "gqa".to_string(),
                num_q_heads: 32,
                num_kv_heads: 8,
                head_dim: 128,
                has_v_proj: true,
                has_double_width_gated_q: false,
                symmetry_group: "GL(d_k)xGL(d_v)xS_H".to_string(),
                window_size: None,
                partial_rope_dims: None,
                layer_indices: (0..36).collect(),
            }],
            detection_source: "preset".to_string(),
        },
        ArchitectureProfile {
            model_id: "Qwen/Qwen3.8-27B".to_string(),
            model_family: "qwen3.8".to_string(),
            license: Some("Apache-2.0".to_string()),
            num_layers: 64,
            hidden_dim: 5120,
            ffn_dim: 17408,
            vocab_size: 151_936,
            tied_embeddings: false,
            norm_type: "zero_centered_one_plus_w_rmsnorm".to_string(),
            activation: "SwiGLU".to_string(),
            logit_softcap: None,
            layer_groups: vec![
                LayerGroupSpec {
                    name: "gated_deltanet".to_string(),
                    count: 48,
                    attention_type: "Qwen3_5GatedDeltaNet".to_string(),
                    num_q_heads: 48,
                    num_kv_heads: 48,
                    head_dim: 128,
                    has_v_proj: true,
                    has_double_width_gated_q: false,
                    symmetry_group: "O(d_k)".to_string(),
                    window_size: None,
                    partial_rope_dims: None,
                    layer_indices: (0..64).filter(|i| i % 4 != 3).collect(),
                },
                LayerGroupSpec {
                    name: "full_attention_every_4th".to_string(),
                    count: 16,
                    attention_type: "full_attention".to_string(),
                    num_q_heads: 48,
                    num_kv_heads: 8,
                    head_dim: 128,
                    has_v_proj: true,
                    has_double_width_gated_q: true,
                    symmetry_group: "split_q_gate_GL(d_k)".to_string(),
                    window_size: None,
                    partial_rope_dims: Some(64),
                    layer_indices: (0..64).filter(|i| i % 4 == 3).collect(),
                },
            ],
            detection_source: "preset".to_string(),
        },
        ArchitectureProfile {
            model_id: "google/gemma-4-31B-it".to_string(),
            model_family: "gemma4".to_string(),
            license: Some("Apache-2.0".to_string()),
            num_layers: 60,
            hidden_dim: 5376,
            ffn_dim: 21504,
            vocab_size: 262_144,
            tied_embeddings: true,
            norm_type: "4_sandwich_rmsnorm_plus_layer_scalar".to_string(),
            activation: "GeGLU".to_string(),
            logit_softcap: Some(30.0),
            layer_groups: vec![
                LayerGroupSpec {
                    name: "sliding_attention".to_string(),
                    count: 50,
                    attention_type: "sliding_attention".to_string(),
                    num_q_heads: 32,
                    num_kv_heads: 16,
                    head_dim: 256,
                    has_v_proj: true,
                    has_double_width_gated_q: false,
                    symmetry_group: "O(d_k)".to_string(),
                    window_size: Some(1024),
                    partial_rope_dims: None,
                    layer_indices: (0..60).filter(|i| i % 6 != 5).collect(),
                },
                LayerGroupSpec {
                    name: "global_k_eq_v_attention".to_string(),
                    count: 10,
                    attention_type: "full_attention_k_eq_v".to_string(),
                    num_q_heads: 16,
                    num_kv_heads: 4,
                    head_dim: 512,
                    has_v_proj: false,
                    has_double_width_gated_q: false,
                    symmetry_group: "S_512".to_string(),
                    window_size: None,
                    partial_rope_dims: None,
                    layer_indices: (0..60).filter(|i| i % 6 == 5).collect(),
                },
            ],
            detection_source: "preset".to_string(),
        },
        ArchitectureProfile {
            model_id: "meta-llama/Llama-3.1-8B".to_string(),
            model_family: "llama".to_string(),
            license: Some("Llama-3.1".to_string()),
            num_layers: 32,
            hidden_dim: 4096,
            ffn_dim: 14336,
            vocab_size: 128_256,
            tied_embeddings: false,
            norm_type: "rmsnorm".to_string(),
            activation: "SwiGLU".to_string(),
            logit_softcap: None,
            layer_groups: vec![LayerGroupSpec {
                name: "gqa".to_string(),
                count: 32,
                attention_type: "gqa".to_string(),
                num_q_heads: 32,
                num_kv_heads: 8,
                head_dim: 128,
                has_v_proj: true,
                has_double_width_gated_q: false,
                symmetry_group: "GL(d_k)xGL(d_v)xS_H".to_string(),
                window_size: None,
                partial_rope_dims: None,
                layer_indices: (0..32).collect(),
            }],
            detection_source: "preset".to_string(),
        },
        ArchitectureProfile {
            model_id: "deepseek-ai/DeepSeek-V3".to_string(),
            model_family: "deepseek".to_string(),
            license: Some("MIT".to_string()),
            num_layers: 61,
            hidden_dim: 7168,
            ffn_dim: 18432,
            vocab_size: 129_280,
            tied_embeddings: false,
            norm_type: "rmsnorm".to_string(),
            activation: "SwiGLU".to_string(),
            logit_softcap: None,
            layer_groups: vec![LayerGroupSpec {
                name: "mla".to_string(),
                count: 61,
                attention_type: "mla".to_string(),
                num_q_heads: 128,
                num_kv_heads: 128,
                head_dim: 128,
                has_v_proj: true,
                has_double_width_gated_q: false,
                symmetry_group: "GL(d_k)xGL(d_v)xS_H".to_string(),
                window_size: None,
                partial_rope_dims: Some(64),
                layer_indices: (0..61).collect(),
            }],
            detection_source: "preset".to_string(),
        },
        ArchitectureProfile {
            model_id: "thinkingmachines/Inkling-2-Mini".to_string(),
            model_family: "inkling2_loop".to_string(),
            license: Some("Apache-2.0".to_string()),
            num_layers: 24,
            hidden_dim: 2304,
            ffn_dim: 1152,
            vocab_size: 201_024,
            tied_embeddings: false,
            norm_type: "rmsnorm".to_string(),
            activation: "SwiGLU".to_string(),
            logit_softcap: None,
            layer_groups: vec![
                LayerGroupSpec {
                    name: "sliding_attention".to_string(),
                    count: 20,
                    attention_type: "sliding_attention".to_string(),
                    num_q_heads: 24,
                    num_kv_heads: 8,
                    head_dim: 128,
                    has_v_proj: true,
                    has_double_width_gated_q: false,
                    symmetry_group: "O(d_k)".to_string(),
                    window_size: Some(1024),
                    partial_rope_dims: None,
                    layer_indices: (0..24).filter(|i| i % 6 != 5).collect(),
                },
                LayerGroupSpec {
                    name: "full_attention".to_string(),
                    count: 4,
                    attention_type: "full_attention".to_string(),
                    num_q_heads: 24,
                    num_kv_heads: 8,
                    head_dim: 128,
                    has_v_proj: true,
                    has_double_width_gated_q: false,
                    symmetry_group: "GL(d_k)xGL(d_v)xS_H".to_string(),
                    window_size: None,
                    partial_rope_dims: None,
                    layer_indices: (0..24).filter(|i| i % 6 == 5).collect(),
                },
            ],
            detection_source: "preset".to_string(),
        },
        ArchitectureProfile {
            model_id: "openai/gpt-oss-20b".to_string(),
            model_family: "gpt_oss".to_string(),
            license: Some("Apache-2.0".to_string()),
            num_layers: 24,
            hidden_dim: 2880,
            ffn_dim: 2880,
            vocab_size: 201_088,
            tied_embeddings: false,
            norm_type: "rmsnorm".to_string(),
            activation: "QuickGELU".to_string(),
            logit_softcap: None,
            layer_groups: vec![
                LayerGroupSpec {
                    name: "sliding_attention".to_string(),
                    count: 12,
                    attention_type: "sliding_attention".to_string(),
                    num_q_heads: 64,
                    num_kv_heads: 8,
                    head_dim: 64,
                    has_v_proj: true,
                    has_double_width_gated_q: false,
                    symmetry_group: "O(d_k)".to_string(),
                    window_size: Some(128),
                    partial_rope_dims: None,
                    layer_indices: (0..24).filter(|i| i % 2 == 0).collect(),
                },
                LayerGroupSpec {
                    name: "full_attention".to_string(),
                    count: 12,
                    attention_type: "full_attention".to_string(),
                    num_q_heads: 64,
                    num_kv_heads: 8,
                    head_dim: 64,
                    has_v_proj: true,
                    has_double_width_gated_q: false,
                    symmetry_group: "GL(d_k)xGL(d_v)xS_H".to_string(),
                    window_size: None,
                    partial_rope_dims: None,
                    layer_indices: (0..24).filter(|i| i % 2 == 1).collect(),
                },
            ],
            detection_source: "preset".to_string(),
        },
    ]
}

/// Look up an architecture preset by `model_id` or Tier 3 preset alias (`Inkling2Loop`, `GptOss`).
pub fn get_arch_preset(model_id: &str) -> Result<ArchitectureProfile, SchlierenError> {
    let canonical = match model_id {
        "Inkling2Loop" | "inkling2_loop" => "thinkingmachines/Inkling-2-Mini",
        "GptOss" | "gpt_oss" => "openai/gpt-oss-20b",
        other => other,
    };
    all_arch_presets()
        .into_iter()
        .find(|p| p.model_id == canonical)
        .ok_or_else(|| {
            SchlierenError::NotFound(format!("unknown architecture preset: '{model_id}'"))
        })
}

fn is_clippable_linear_follower(next: Option<&&str>) -> bool {
    match next {
        None => true,
        Some(&seg) => {
            matches!(
                seg,
                "weight"
                    | "bias"
                    | "lora_A"
                    | "lora_B"
                    | "lora_magnitude_vector"
                    | "blocks"
                    | "scales"
            ) || seg.starts_with("lora_")
        }
    }
}

fn normalize_clippable_linear_segments(segments: &[&str]) -> String {
    let mut out = Vec::with_capacity(segments.len());
    for (i, &seg) in segments.iter().enumerate() {
        if seg == "linear" && i > 0 && is_clippable_linear_follower(segments.get(i + 1)) {
            continue;
        }
        out.push(seg);
    }
    out.join(".")
}

/// Extract `(layer_index, normalized_module_name)` from a checkpoint or LoRA tensor key.
///
/// Normalizes `Gemma4ClippableLinear` `.linear` wrapper segments (e.g.
/// `...q_proj.linear.lora_A.weight` -> `...q_proj.lora_A.weight`).
pub fn parse_layer_and_module(tensor_name: &str) -> (Option<usize>, String) {
    let mut trimmed = tensor_name;
    for prefix in ["base_model.model.", "model."] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            trimmed = rest;
        }
    }
    let parts: Vec<&str> = trimmed.split('.').collect();
    for (idx, part) in parts.iter().enumerate() {
        if *part == "layers"
            && let Some(num_str) = parts.get(idx + 1)
            && let Ok(layer_idx) = num_str.parse::<usize>()
        {
            let rest = if idx + 2 < parts.len() {
                normalize_clippable_linear_segments(&parts[(idx + 2)..])
            } else {
                String::new()
            };
            return (Some(layer_idx), rest);
        }
    }
    (None, normalize_clippable_linear_segments(&parts))
}

#[derive(Default)]
struct ObservedLayer {
    has_linear_attn: bool,
    has_q_proj: bool,
    has_k_proj: bool,
    has_v_proj: bool,
    q_rows: Option<usize>,
    k_rows: Option<usize>,
    o_cols: Option<usize>,
    hidden_dim: Option<usize>,
}

/// Infer an `ArchitectureProfile` from optional HuggingFace `config.json` and tensor shapes.
pub fn detect_architecture(
    config_json: Option<&serde_json::Value>,
    tensor_shapes: &BTreeMap<String, Vec<usize>>,
) -> ArchitectureProfile {
    let mut per_layer: BTreeMap<usize, ObservedLayer> = BTreeMap::new();
    let mut max_layer_idx: Option<usize> = None;
    let mut inferred_hidden = 0_usize;
    let mut inferred_ffn = 0_usize;
    let mut inferred_vocab = 0_usize;
    let mut has_lm_head = false;

    for (name, shape) in tensor_shapes {
        if name.contains("lm_head") {
            has_lm_head = true;
            if shape.len() == 2 {
                inferred_vocab = inferred_vocab.max(shape[0]);
                inferred_hidden = inferred_hidden.max(shape[1]);
            }
        }
        if name.contains("embed_tokens") && shape.len() == 2 {
            inferred_vocab = inferred_vocab.max(shape[0]);
            inferred_hidden = inferred_hidden.max(shape[1]);
        }

        let (layer_opt, module) = parse_layer_and_module(name);
        let Some(layer_idx) = layer_opt else {
            continue;
        };
        max_layer_idx = Some(max_layer_idx.map_or(layer_idx, |m| m.max(layer_idx)));
        let entry = per_layer.entry(layer_idx).or_default();

        if module.contains("linear_attn")
            || module.contains("gated_deltanet")
            || module.contains("delta_net")
        {
            entry.has_linear_attn = true;
        }
        if module.contains("q_proj") && !module.contains("lora_A") && shape.len() == 2 {
            entry.has_q_proj = true;
            entry.q_rows = Some(shape[0]);
            entry.hidden_dim = Some(shape[1]);
            inferred_hidden = inferred_hidden.max(shape[1]);
        }
        if module.contains("k_proj") && !module.contains("lora_A") && shape.len() == 2 {
            entry.has_k_proj = true;
            entry.k_rows = Some(shape[0]);
        }
        if module.contains("v_proj") {
            entry.has_v_proj = true;
        }
        if module.contains("o_proj") && !module.contains("lora_B") && shape.len() == 2 {
            entry.o_cols = Some(shape[1]);
        }
        if (module.contains("gate_proj") || module.contains("up_proj"))
            && !module.contains("lora_A")
            && shape.len() == 2
        {
            inferred_ffn = inferred_ffn.max(shape[0]);
        }
    }

    let cfg_str = |k: &str| -> Option<String> {
        config_json
            .and_then(|c| c.get(k))
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
    };
    let cfg_usize = |k: &str| -> Option<usize> {
        config_json
            .and_then(|c| c.get(k))
            .and_then(|v| v.as_u64())
            .and_then(|n| usize::try_from(n).ok())
    };
    let cfg_bool =
        |k: &str| -> Option<bool> { config_json.and_then(|c| c.get(k)).and_then(|v| v.as_bool()) };
    let cfg_f64 =
        |k: &str| -> Option<f64> { config_json.and_then(|c| c.get(k)).and_then(|v| v.as_f64()) };

    let cfg_arch_hint = config_json
        .and_then(|c| c.get("architectures"))
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.iter().find_map(|x| x.as_str()));
    let model_type = cfg_str("model_type").unwrap_or_else(|| match cfg_arch_hint {
        Some(a) if a.contains("Inkling2Loop") => "inkling2_loop".to_string(),
        Some(a) if a.contains("GptOss") => "gpt_oss".to_string(),
        _ => "generic".to_string(),
    });
    let num_layers = cfg_usize("num_hidden_layers")
        .or_else(|| max_layer_idx.map(|m| m + 1))
        .unwrap_or(per_layer.len());
    let hidden_dim = cfg_usize("hidden_size").unwrap_or(inferred_hidden);
    let ffn_dim = cfg_usize("intermediate_size").unwrap_or(inferred_ffn);
    let vocab_size = cfg_usize("vocab_size").unwrap_or(inferred_vocab);
    let tied_embeddings = cfg_bool("tie_word_embeddings").unwrap_or(!has_lm_head && vocab_size > 0);
    let num_q_heads = cfg_usize("num_attention_heads").unwrap_or(0);
    let num_kv_heads = cfg_usize("num_key_value_heads").unwrap_or(num_q_heads);
    let head_dim = cfg_usize("head_dim").unwrap_or_else(|| {
        if num_q_heads > 0 && hidden_dim > 0 {
            hidden_dim / num_q_heads
        } else {
            0
        }
    });
    let sliding_window = cfg_usize("sliding_window");
    let k_eq_v_cfg = cfg_bool("attention_k_eq_v").unwrap_or(false);
    let logit_softcap = cfg_f64("final_logit_softcapping");
    let partial_rope_dims = cfg_f64("partial_rotary_factor").and_then(|f| {
        if head_dim > 0 && (f - 1.0).abs() > 1e-6 {
            Some(((head_dim as f64) * f).round() as usize)
        } else {
            None
        }
    });

    let layer_types: Vec<String> = config_json
        .and_then(|c| c.get("layer_types"))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default();

    let mut groups: BTreeMap<String, LayerGroupSpec> = BTreeMap::new();
    for layer_idx in 0..num_layers {
        let obs = per_layer.get(&layer_idx);
        let lt = layer_types.get(layer_idx).map(String::as_str);

        let is_deltanet = lt == Some("linear_attention") || obs.is_some_and(|o| o.has_linear_attn);
        let is_sliding = lt == Some("sliding_attention");
        let is_k_eq_v = !is_deltanet
            && !is_sliding
            && (k_eq_v_cfg || obs.is_some_and(|o| o.has_k_proj && !o.has_v_proj && o.has_q_proj));

        let is_double_gated_q = !is_deltanet
            && obs.is_some_and(|o| match (o.q_rows, o.o_cols) {
                (Some(qr), Some(oc)) if oc > 0 && qr == 2 * oc => true,
                (Some(qr), _) if num_q_heads > 0 && head_dim > 0 => {
                    qr == 2 * num_q_heads * head_dim
                }
                _ => false,
            });

        let (key, spec) = if is_deltanet {
            (
                "gated_deltanet".to_string(),
                LayerGroupSpec {
                    name: "gated_deltanet".to_string(),
                    count: 1,
                    attention_type: "Qwen3_5GatedDeltaNet".to_string(),
                    num_q_heads: num_q_heads.max(1),
                    num_kv_heads: num_q_heads.max(1),
                    head_dim: head_dim.max(128),
                    has_v_proj: true,
                    has_double_width_gated_q: false,
                    symmetry_group: "O(d_k)".to_string(),
                    window_size: None,
                    partial_rope_dims: None,
                    layer_indices: vec![layer_idx],
                },
            )
        } else if is_k_eq_v {
            let hd = cfg_usize("global_head_dim").unwrap_or_else(|| {
                obs.and_then(|o| o.k_rows)
                    .map(|kr| kr.checked_div(num_kv_heads).unwrap_or(kr))
                    .unwrap_or(head_dim)
            });
            (
                "global_k_eq_v_attention".to_string(),
                LayerGroupSpec {
                    name: "global_k_eq_v_attention".to_string(),
                    count: 1,
                    attention_type: "full_attention_k_eq_v".to_string(),
                    num_q_heads,
                    num_kv_heads,
                    head_dim: hd,
                    has_v_proj: false,
                    has_double_width_gated_q: false,
                    symmetry_group: format!("S_{}", hd.max(1)),
                    window_size: None,
                    partial_rope_dims,
                    layer_indices: vec![layer_idx],
                },
            )
        } else if is_sliding {
            (
                "sliding_attention".to_string(),
                LayerGroupSpec {
                    name: "sliding_attention".to_string(),
                    count: 1,
                    attention_type: "sliding_attention".to_string(),
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    has_v_proj: true,
                    has_double_width_gated_q: false,
                    symmetry_group: "O(d_k)".to_string(),
                    window_size: sliding_window,
                    partial_rope_dims: None,
                    layer_indices: vec![layer_idx],
                },
            )
        } else if is_double_gated_q {
            (
                "full_attention_gated_q".to_string(),
                LayerGroupSpec {
                    name: "full_attention_gated_q".to_string(),
                    count: 1,
                    attention_type: "full_attention".to_string(),
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    has_v_proj: true,
                    has_double_width_gated_q: true,
                    symmetry_group: "split_q_gate_GL(d_k)".to_string(),
                    window_size: None,
                    partial_rope_dims,
                    layer_indices: vec![layer_idx],
                },
            )
        } else {
            (
                "gqa".to_string(),
                LayerGroupSpec {
                    name: "gqa".to_string(),
                    count: 1,
                    attention_type: "gqa".to_string(),
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    has_v_proj: true,
                    has_double_width_gated_q: false,
                    symmetry_group: "GL(d_k)xGL(d_v)xS_H".to_string(),
                    window_size: None,
                    partial_rope_dims,
                    layer_indices: vec![layer_idx],
                },
            )
        };

        groups
            .entry(key)
            .and_modify(|existing| {
                existing.count += 1;
                existing.layer_indices.push(layer_idx);
            })
            .or_insert(spec);
    }

    let norm_type = if model_type.contains("gemma4") {
        "4_sandwich_rmsnorm_plus_layer_scalar"
    } else if model_type.contains("qwen3_5") || model_type.contains("qwen3_8") {
        "zero_centered_one_plus_w_rmsnorm"
    } else if model_type.contains("qwen3") {
        "per_head_qk_rmsnorm"
    } else {
        "rmsnorm"
    }
    .to_string();

    let activation = cfg_str("hidden_act").unwrap_or_else(|| {
        if model_type.contains("gpt_oss") {
            "QuickGELU".to_string()
        } else {
            "SwiGLU".to_string()
        }
    });
    let detection_source = if config_json.is_some() && !tensor_shapes.is_empty() {
        "config+tensors"
    } else if config_json.is_some() {
        "config_only"
    } else {
        "tensors_only"
    }
    .to_string();

    ArchitectureProfile {
        model_id: cfg_str("_name_or_path").unwrap_or_else(|| model_type.clone()),
        model_family: model_type,
        license: None,
        num_layers,
        hidden_dim,
        ffn_dim,
        vocab_size,
        tied_embeddings,
        norm_type,
        activation,
        logit_softcap,
        layer_groups: groups.into_values().collect(),
        detection_source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_hybrid_qwen_and_gemma_k_eq_v_shapes() {
        let mut shapes = BTreeMap::new();
        shapes.insert(
            "model.layers.0.linear_attn.q_proj.weight".to_string(),
            vec![16, 32],
        );
        shapes.insert(
            "model.layers.1.self_attn.q_proj.weight".to_string(),
            vec![64, 32],
        );
        shapes.insert(
            "model.layers.1.self_attn.k_proj.weight".to_string(),
            vec![16, 32],
        );
        shapes.insert(
            "model.layers.1.self_attn.v_proj.weight".to_string(),
            vec![16, 32],
        );
        shapes.insert(
            "model.layers.1.self_attn.o_proj.weight".to_string(),
            vec![32, 32],
        );

        let cfg = serde_json::json!({
            "model_type": "qwen3_8_hybrid",
            "num_hidden_layers": 2,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8
        });
        let prof = detect_architecture(Some(&cfg), &shapes);
        assert_eq!(prof.num_layers, 2);
        assert!(
            prof.layer_groups
                .iter()
                .any(|g| g.attention_type == "Qwen3_5GatedDeltaNet")
        );
        assert!(prof.layer_groups.iter().any(|g| g.has_double_width_gated_q));

        let mut gemma_shapes = BTreeMap::new();
        gemma_shapes.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            vec![32, 32],
        );
        gemma_shapes.insert(
            "model.layers.0.self_attn.k_proj.weight".to_string(),
            vec![16, 32],
        );
        let gemma_cfg = serde_json::json!({
            "model_type": "gemma4",
            "num_hidden_layers": 1,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "attention_k_eq_v": true,
            "final_logit_softcapping": 30.0
        });
        let gemma_prof = detect_architecture(Some(&gemma_cfg), &gemma_shapes);
        assert!(gemma_prof.layer_groups.iter().any(|g| !g.has_v_proj));
        assert_eq!(gemma_prof.logit_softcap, Some(30.0));
    }

    #[test]
    fn normalizes_gemma4_clippable_linear_wrapper_segments() {
        assert_eq!(
            parse_layer_and_module("model.layers.0.self_attn.q_proj.linear.weight"),
            (Some(0), "self_attn.q_proj.weight".to_string())
        );
        assert_eq!(
            parse_layer_and_module(
                "base_model.model.model.layers.3.self_attn.q_proj.linear.lora_A.weight"
            ),
            (Some(3), "self_attn.q_proj.lora_A.weight".to_string())
        );
        assert_eq!(
            parse_layer_and_module("model.layers.5.mlp.gate_proj.linear"),
            (Some(5), "mlp.gate_proj".to_string())
        );
        assert_eq!(
            parse_layer_and_module("model.layers.2.linear_attn.q_proj.weight"),
            (Some(2), "linear_attn.q_proj.weight".to_string())
        );
        assert_eq!(
            parse_layer_and_module("linear.weight"),
            (None, "linear.weight".to_string())
        );
    }

    #[test]
    fn tier3_inkling2_loop_and_gpt_oss_presets_and_detection() {
        let ink = get_arch_preset("thinkingmachines/Inkling-2-Mini").unwrap();
        assert_eq!(ink, get_arch_preset("Inkling2Loop").unwrap());
        assert_eq!(ink.model_family, "inkling2_loop");
        assert_eq!(ink.num_layers, 24);
        assert_eq!(ink.hidden_dim, 2304);
        assert_eq!(ink.layer_groups.iter().map(|g| g.count).sum::<usize>(), 24);

        let gpt = get_arch_preset("openai/gpt-oss-20b").unwrap();
        assert_eq!(gpt, get_arch_preset("GptOss").unwrap());
        assert_eq!(gpt.model_family, "gpt_oss");
        assert_eq!(gpt.num_layers, 24);
        assert_eq!(gpt.hidden_dim, 2880);
        assert_eq!(gpt.activation, "QuickGELU");
        assert_eq!(gpt.layer_groups.iter().map(|g| g.count).sum::<usize>(), 24);

        let ink_cfg = serde_json::json!({
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "num_hidden_layers": 2,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "sliding_window": 1024,
            "layer_types": ["sliding_attention", "full_attention"]
        });
        let ink_det = detect_architecture(Some(&ink_cfg), &BTreeMap::new());
        assert_eq!(ink_det.model_family, "inkling2_loop");
        assert_eq!(ink_det.layer_groups.len(), 2);

        let gpt_cfg = serde_json::json!({
            "model_type": "gpt_oss",
            "num_hidden_layers": 2,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "sliding_window": 128,
            "layer_types": ["sliding_attention", "full_attention"]
        });
        let gpt_det = detect_architecture(Some(&gpt_cfg), &BTreeMap::new());
        assert_eq!(gpt_det.model_family, "gpt_oss");
        assert_eq!(gpt_det.activation, "QuickGELU");
    }
}
