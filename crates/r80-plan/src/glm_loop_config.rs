// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — GLM-5.4 (`glm_loop`): the looped layers, the shared token picks and their schedule.

use std::ops::Range;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model_config::ModelConfig;

/// The index search normalises its keys with a LayerNorm whose epsilon is not in `config.json`.
const INDEX_NORM_EPS: f32 = 1e-6;

/// Bytes of the two FP32 scales of a row or an index key.
const SCALES: usize = 8;

/// What `glm_loop` has beyond the fields every family shares.
///
/// Layers run as prelude, loop (`cycles` times, same weights) and coda. Attention reads the
/// `dsa_topk` tokens an index search picked; most layers reuse the picks of an earlier layer.
/// Later cycles reuse the first cycle's picks and its keys and values, and add a window over
/// their own last `window` tokens.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlmLoopSpec {
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    /// Leading layers with a dense FFN; the others are MoE.
    pub dense_layers: usize,
    pub prelude: usize,
    pub looped: usize,
    pub cycles: usize,
    pub window: usize,
    /// Layers that search the index themselves.
    pub searches: Vec<bool>,
}

/// One run of one layer. The model runs them in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerPass {
    pub layer: usize,
    pub cycle: usize,
    /// The layer whose token picks this pass reads. Equal to `layer` if it searches itself.
    pub picks_from: usize,
}

impl LayerPass {
    /// Later cycles never search, not even in layers that own an index.
    pub fn searches(&self) -> bool {
        self.cycle == 0 && self.picks_from == self.layer
    }
}

impl GlmLoopSpec {
    pub fn num_layers(&self) -> usize {
        self.searches.len()
    }

    pub fn loop_range(&self) -> Range<usize> {
        self.prelude..self.prelude + self.looped
    }

    /// Every pass in the order in which the model runs them (106 for GLM-5.4).
    pub fn passes(&self) -> Vec<LayerPass> {
        let picks: Vec<usize> = (0..self.num_layers())
            .scan(0, |last, layer| {
                if self.searches[layer] {
                    *last = layer;
                }
                Some(*last)
            })
            .collect();
        let pass = |cycle: usize| {
            let picks = &picks;
            move |layer: usize| LayerPass {
                layer,
                cycle,
                picks_from: picks[layer],
            }
        };
        let looped = self.loop_range();
        let coda = looped.end..self.num_layers();
        (0..looped.start)
            .map(pass(0))
            .chain((0..self.cycles).flat_map(|cycle| looped.clone().map(pass(cycle))))
            // The coda goes on with the first cycle's picks.
            .chain(coda.map(pass(0)))
            .collect()
    }

    /// Bytes one token of context takes on every card that runs `layers`: latent keys and values in
    /// 4 bits, rotary keys in 8 with two FP32 scales, and in the layers that search an 8-bit index
    /// key with two.
    pub fn kv_bytes_per_token(&self, layers: Range<usize>, index_dim: usize) -> usize {
        let row = self.kv_lora_rank / 2 + self.qk_rope_head_dim + SCALES;
        let layers = layers.start..layers.end.min(self.num_layers());
        let own_index = self.searches[layers.clone()].iter().filter(|&&s| s).count();
        layers.len() * row + own_index * (index_dim + SCALES)
    }

    /// What a card needs at least per token of context with all rows in CPU RAM, if it would need
    /// `token_bytes` with all of them on the card: its index keys and two copies of a row.
    pub(crate) fn least_token_bytes(token_bytes: u64) -> u64 {
        const ROW: u64 = 328;
        const KEY: u64 = 136;
        // At most four layers in a row share the picks of one search.
        2 * ROW + token_bytes * KEY / (4 * ROW + KEY)
    }

    /// Bytes per token of context on a card of the stage with these layers, or with all of them.
    pub(crate) fn token_bytes(&self, cfg: &ModelConfig, stage: Option<(usize, usize)>) -> u64 {
        let layers = match stage {
            Some((first, end)) if first < end => first..end,
            _ => 0..self.num_layers(),
        };
        self.kv_bytes_per_token(layers, cfg.dsa_head_dim) as u64
    }

    fn parse(text: &Value, num_layers: usize) -> Result<Self> {
        let get = |key: &str| -> Result<usize> {
            text.get(key)
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .with_context(|| format!("glm_loop config.json: `{key}` is missing or not a count"))
        };
        let must_be = |key: &str, want: Value| -> Result<()> {
            let found = text.get(key).unwrap_or(&want);
            ensure!(
                *found == want,
                "glm_loop config.json: `{key}` is {found}, this engine only runs {want}"
            );
            Ok(())
        };
        for key in [
            "rope_interleave",
            "indexer_rope_interleave",
            "norm_topk_prob",
        ] {
            must_be(key, true.into())?;
        }
        for key in ["n_group", "topk_group", "n_shared_experts"] {
            must_be(key, 1.into())?;
        }
        must_be("scoring_func", "sigmoid".into())?;
        must_be("topk_method", "noaux_tc".into())?;
        must_be("hidden_act", "silu".into())?;
        must_be("attention_bias", false.into())?;

        let searches = match text.get("indexer_types").and_then(Value::as_array) {
            Some(types) => types
                .iter()
                .map(|t| match t.as_str() {
                    Some("full") => Ok(true),
                    Some("shared") => Ok(false),
                    _ => anyhow::bail!("glm_loop config.json: unknown indexer type {t}"),
                })
                .collect::<Result<Vec<bool>>>()?,
            None => (0..num_layers).map(|i| i < 3 || i % 4 == 2).collect(),
        };
        let spec = Self {
            q_lora_rank: get("q_lora_rank")?,
            kv_lora_rank: get("kv_lora_rank")?,
            qk_nope_head_dim: get("qk_nope_head_dim")?,
            qk_rope_head_dim: get("qk_rope_head_dim")?,
            v_head_dim: get("v_head_dim")?,
            dense_layers: get("first_k_dense_replace")?,
            prelude: get("loop_prelude_layers")?,
            looped: get("loop_layers")?,
            cycles: get("loop_cycles")?,
            window: get("loop_swa_window")?,
            searches,
        };
        ensure!(
            spec.searches.len() == num_layers && spec.searches.first() == Some(&true),
            "glm_loop config.json: `indexer_types` must name all {num_layers} layers and start with a full one"
        );
        ensure!(
            spec.prelude + spec.looped + get("loop_coda_layers")? == num_layers,
            "glm_loop config.json: prelude, loop and coda do not add up to {num_layers} layers"
        );
        ensure!(
            spec.cycles >= 1 && spec.dense_layers <= spec.prelude,
            "glm_loop config.json: {} cycles with {} dense layers are not supported",
            spec.cycles,
            spec.dense_layers
        );
        if let Some(kinds) = text.get("mlp_layer_types").and_then(Value::as_array) {
            let dense = |i: usize| {
                if i < spec.dense_layers {
                    "dense"
                } else {
                    "sparse"
                }
            };
            ensure!(
                kinds.len() == num_layers
                    && kinds
                        .iter()
                        .enumerate()
                        .all(|(i, k)| k.as_str() == Some(dense(i))),
                "glm_loop config.json: dense layers behind the first {} are not supported",
                spec.dense_layers
            );
        }
        Ok(spec)
    }
}

pub(crate) fn is_glm_loop(arch: &str, model_type: &str) -> bool {
    arch.contains("glmloop") || model_type.contains("glm_loop")
}

/// Fills the shared fields whose names or meaning differ in `glm_loop`, and the family's own part.
pub(crate) fn apply(cfg: &mut ModelConfig, text: &Value) -> Result<()> {
    let spec = GlmLoopSpec::parse(text, cfg.num_hidden_layers)?;
    let get = |key: &str, default: usize| {
        text.get(key)
            .and_then(Value::as_u64)
            .map_or(default, |v| v as usize)
    };
    cfg.head_dim = spec.qk_nope_head_dim + spec.qk_rope_head_dim;
    ensure!(
        get("qk_head_dim", cfg.head_dim) == cfg.head_dim,
        "glm_loop config.json: `qk_head_dim` is not the sum of its two parts"
    );
    cfg.rotary_dim = spec.qk_rope_head_dim;
    cfg.partial_rotary_factor = cfg.rotary_dim as f64 / cfg.head_dim.max(1) as f64;
    cfg.shared_expert_intermediate_size = cfg.moe_intermediate_size;
    cfg.moe_routed_scale = text
        .get("routed_scaling_factor")
        .and_then(Value::as_f64)
        .unwrap_or(1.0) as f32;
    cfg.dsa_topk = get("index_topk", 2048);
    cfg.dsa_num_heads = get("index_n_heads", 32);
    cfg.dsa_head_dim = get("index_head_dim", 128);
    cfg.dsa_norm_eps = INDEX_NORM_EPS;
    cfg.glm_loop = Some(spec);
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use serde_json::json;

    use super::*;
    use crate::model_config::{LayerKind, ModelFamily, QuantScheme};

    /// The released `config.json` without its vision part and lists of unquantised modules.
    pub(crate) fn released() -> Value {
        let mut config: Value = serde_json::from_str(
            r#"{
    "architectures": ["GlmLoopForConditionalGeneration"],
    "eos_token_id": [154820, 154827, 154829], "model_type": "glm_loop",
    "text_config": {
        "attention_bias": false, "eos_token_id": [154820, 154827, 154829],
        "first_k_dense_replace": 3, "hidden_act": "silu", "hidden_size": 6144,
        "index_head_dim": 128, "index_n_heads": 32, "index_topk": 2048,
        "indexer_rope_interleave": true, "intermediate_size": 12288, "kv_lora_rank": 512,
        "loop_coda_layers": 24, "loop_cycles": 2, "loop_layers": 28,
        "loop_prelude_layers": 26, "loop_swa_window": 128,
        "max_position_embeddings": 1048576, "model_type": "glm_loop_text",
        "moe_intermediate_size": 2048, "n_group": 1, "n_routed_experts": 256,
        "n_shared_experts": 1, "norm_topk_prob": true, "num_attention_heads": 64,
        "num_experts_per_tok": 8, "num_hidden_layers": 78, "num_key_value_heads": 64,
        "num_nextn_predict_layers": 1, "q_lora_rank": 2048, "qk_head_dim": 256,
        "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "rms_norm_eps": 1e-5,
        "rope_interleave": true,
        "rope_parameters": {"mrope_section": [8, 12, 12], "partial_rotary_factor": 1.0,
            "rope_theta": 8000000, "rope_type": "default"},
        "routed_scaling_factor": 2.5, "scoring_func": "sigmoid", "topk_group": 1,
        "topk_method": "noaux_tc", "v_head_dim": 256, "vocab_size": 154880
    },
    "quantization_config": {"quant_method": "mxfp8", "fmt": "e4m3", "scale_fmt": "ue8m0",
        "weight_block_size": [1, 32]}
}"#,
        )
        .unwrap();
        config["text_config"]["layer_types"] = json!(vec!["indexed_attention"; 78]);
        config
    }

    #[test]
    fn the_released_config_is_read_completely() {
        let cfg = ModelConfig::from_json_value(&released()).unwrap();
        assert_eq!(cfg.family, ModelFamily::GlmLoop);
        assert_eq!(cfg.quant_scheme, QuantScheme::Fp8Block);
        assert_eq!((cfg.hidden_size, cfg.vocab_size), (6144, 154_880));
        assert_eq!((cfg.head_dim, cfg.rotary_dim), (256, 64));
        assert_eq!((cfg.rope_theta, cfg.rms_norm_eps), (8e6, 1e-5));
        assert_eq!(cfg.mrope_section, Some([8, 12, 12]));
        assert_eq!((cfg.num_experts, cfg.num_experts_per_tok), (256, 8));
        assert_eq!(
            (cfg.moe_intermediate_size, cfg.moe_routed_scale),
            (2048, 2.5)
        );
        assert_eq!(cfg.shared_expert_intermediate_size, 2048);
        assert_eq!(
            (cfg.dsa_topk, cfg.dsa_num_heads, cfg.dsa_head_dim),
            (2048, 32, 128)
        );
        assert_eq!(cfg.eos_token_ids, [154_820, 154_827, 154_829]);
        assert_eq!(cfg.layer_types, vec![LayerKind::MlaAttention; 78]);
        let spec = cfg.glm_loop.unwrap();
        assert_eq!(
            (spec.q_lora_rank, spec.kv_lora_rank, spec.v_head_dim),
            (2048, 512, 256)
        );
        assert_eq!((spec.dense_layers, spec.window), (3, 128));
        assert_eq!(spec.loop_range(), 26..54);
    }

    #[test]
    fn passes_follow_the_reference_model() {
        let spec = ModelConfig::from_json_value(&released())
            .unwrap()
            .glm_loop
            .unwrap();
        let passes = spec.passes();
        assert_eq!(passes.len(), 106);
        let order: Vec<usize> = (0..54).chain(26..54).chain(54..78).collect();
        assert_eq!(passes.iter().map(|p| p.layer).collect::<Vec<_>>(), order);
        assert!(passes[54..82].iter().all(|p| p.cycle == 1 && !p.searches()));
        // 26, 30, ... 50 search in the first cycle only; layer 54 is an anchor again.
        let searching: Vec<usize> = passes
            .iter()
            .filter(|p| p.searches())
            .map(|p| p.layer)
            .collect();
        let anchors: Vec<usize> = [0, 1, 2].into_iter().chain((6..78).step_by(4)).collect();
        assert_eq!(searching, anchors);
        for (first, second) in passes[26..54].iter().zip(&passes[54..82]) {
            assert_eq!(
                (first.layer, first.picks_from),
                (second.layer, second.picks_from)
            );
        }
        assert_eq!(passes[25].picks_from, 22);
        assert_eq!(passes[53].picks_from, 50);
        assert_eq!(
            passes[82],
            LayerPass {
                layer: 54,
                cycle: 0,
                picks_from: 54
            }
        );
        assert_eq!(passes[105].picks_from, 74);
    }

    #[test]
    fn a_token_of_context_costs_28_kilobytes() {
        let cfg = ModelConfig::from_json_value(&released()).unwrap();
        let spec = cfg.glm_loop.unwrap();
        let all = spec.kv_bytes_per_token(0..78, cfg.dsa_head_dim);
        assert_eq!(all, 78 * 328 + 21 * 136);
        assert_eq!(
            all,
            spec.kv_bytes_per_token(0..18, 128) + spec.kv_bytes_per_token(18..99, 128)
        );
    }

    #[test]
    fn less_than_an_eighth_of_a_token_must_be_on_the_card() {
        let cfg = ModelConfig::from_json_value(&released()).unwrap();
        let spec = cfg.glm_loop.unwrap();
        for layers in [0..18, 18..78] {
            let searches = spec.searches[layers.clone()].iter().filter(|&&s| s).count();
            let all = spec.kv_bytes_per_token(layers, cfg.dsa_head_dim) as u64;
            let least = GlmLoopSpec::least_token_bytes(all);
            let real = 2 * 328 + searches as u64 * 136;
            assert!(least <= real && least * 5 > real * 4, "{least} {real}");
        }
    }

    #[test]
    fn variants_the_engine_cannot_run_are_refused() {
        for (key, value) in [
            ("scoring_func", json!("softmax")),
            ("n_group", json!(4)),
            ("rope_interleave", json!(false)),
            ("loop_layers", json!(27)),
            ("indexer_types", json!(["full", "shared"])),
            ("q_lora_rank", Value::Null),
            ("qk_head_dim", json!(128)),
        ] {
            let mut config = released();
            config["text_config"][key] = value;
            let error = ModelConfig::from_json_value(&config)
                .unwrap_err()
                .to_string();
            assert!(error.contains("glm_loop"), "{key}: {error}");
        }
    }
}
