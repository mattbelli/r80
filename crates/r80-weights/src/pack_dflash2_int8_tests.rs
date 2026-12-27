// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — INT8 drafter packer: every matrix lands on the right card, and the words beside them.

use std::fs;

use serde_json::{Value, json};

use super::*;
use crate::onecw_writer::OnecwFile;
use crate::pack_dflash2::tests::{TmpGuard, bf16, decode_f16, decode_i32, write_st};
use crate::pack_sm8::tests::unpack;

const HIDDEN: usize = 384;
const HEADS: usize = 6;
const KEYS: usize = 3;
const WIDTH: usize = 768;
const WORDS: usize = 100;

fn config() -> Value {
    json!({
        "architectures": ["DFlash2DraftModel"],
        "aux_hidden_state_layer_ids": [82, 88, 94, 100, 106],
        "block_size": 8,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "mask_token_id": 154856,
        "sample_from_anchor": false,
        "selector_top_k": 16,
        "sliding_window_non_causal": true,
        "speculators_model_type": "dflash2",
        "transformer_layer_config": {
            "head_dim": 64,
            "hidden_size": HIDDEN,
            "intermediate_size": WIDTH,
            "layer_types": ["sliding_attention"],
            "num_attention_heads": HEADS,
            "num_hidden_layers": 1,
            "num_key_value_heads": KEYS,
            "rope_parameters": {"rope_theta": 8_000_000.0, "rope_type": "default"},
            "sliding_window": 2048
        }
    })
}

/// Different numbers for every tensor and place, exact in BF16.
fn values(name: &str, n: usize) -> Vec<f32> {
    let mut x = name
        .bytes()
        .fold(9u32, |h, b| h.wrapping_mul(31) ^ u32::from(b))
        | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            f32::from_bits((((x % 255) as f32 - 127.0) / 1024.0).to_bits() & 0xFFFF_0000)
        })
        .collect()
}

fn shapes() -> Vec<(String, Vec<usize>)> {
    let l = |name: &str| format!("layers.0.{name}");
    let (q, kv) = (HEADS * 64, KEYS * 64);
    let conv = 2 * 2 * HIDDEN / 16;
    vec![
        ("fc.weight".into(), vec![HIDDEN, 5 * HIDDEN]),
        ("hidden_norm.weight".into(), vec![HIDDEN]),
        ("norm.weight".into(), vec![HIDDEN]),
        (
            "candidate_selector.hidden_projection.weight".into(),
            vec![8, HIDDEN],
        ),
        (
            "candidate_selector.predecessor_codebook".into(),
            vec![WORDS, 8],
        ),
        (
            "candidate_selector.successor_codebook".into(),
            vec![WORDS, 8],
        ),
        (l("input_layernorm.weight"), vec![HIDDEN]),
        (l("post_attention_layernorm.weight"), vec![HIDDEN]),
        (l("self_attn.q_norm.weight"), vec![64]),
        (l("self_attn.k_norm.weight"), vec![64]),
        (l("attention_conv.base_kernel"), vec![2, 2, HIDDEN]),
        (l("mlp_conv.base_kernel"), vec![2, 2, HIDDEN]),
        (
            l("attention_conv.kernel_projection.weight"),
            vec![conv, HIDDEN],
        ),
        (l("mlp_conv.kernel_projection.weight"), vec![conv, HIDDEN]),
        (l("self_attn.q_proj.weight"), vec![q, HIDDEN]),
        (l("self_attn.k_proj.weight"), vec![kv, HIDDEN]),
        (l("self_attn.v_proj.weight"), vec![kv, HIDDEN]),
        (l("self_attn.o_proj.weight"), vec![HIDDEN, q]),
        (l("mlp.gate_proj.weight"), vec![WIDTH, HIDDEN]),
        (l("mlp.up_proj.weight"), vec![WIDTH, HIDDEN]),
        (l("mlp.down_proj.weight"), vec![HIDDEN, WIDTH]),
    ]
}

fn save(path: &Path, tensors: &[(String, Vec<usize>)]) {
    let items: Vec<_> = tensors
        .iter()
        .map(|(name, shape)| {
            let data = bf16(&values(name, shape.iter().product()));
            (name.as_str(), "BF16", shape.clone(), data)
        })
        .collect();
    write_st(path, &items);
}

fn drafter(tag: &str) -> TmpGuard {
    let dir = TmpGuard::new(tag);
    fs::write(dir.0.join("config.json"), config().to_string()).unwrap();
    save(&dir.0.join("model.safetensors"), &shapes());
    fs::create_dir_all(dir.0.join("target").join(RELEASED)).unwrap();
    let words = [(WORD_TABLE_KEYS[0].to_string(), vec![WORDS, HIDDEN])];
    let ends = dir.0.join("target").join(RELEASED).join("ends.safetensors");
    save(&ends, &words);
    dir
}

/// Rows of a packed matrix on one card.
fn matrix(file: &OnecwFile, name: &str) -> (Vec<usize>, Vec<f32>) {
    let read = |part: &str| {
        let key = format!("dflash2.{name}.{part}");
        let shape = file.tensor(&key).unwrap().shape.clone();
        (shape, file.read_tensor_bytes(&key).unwrap().unwrap())
    };
    let ((shape, q), (_, s)) = (read("qweight"), read("scales"));
    let (n, k) = (shape[0] as usize, shape[1] as usize);
    (vec![n, k], unpack(&q, &s, n, k))
}

#[test]
fn a_published_config_gives_the_numbers_the_engine_needs() {
    let spec = DFlash2Spec::from_safetensors_config(&config()).unwrap();
    assert_eq!(spec.target_layer_ids, [81, 87, 93, 99, 105]);
    assert_eq!(
        (spec.is_causal, spec.sliding_window, spec.block_size),
        (false, 2048, 8)
    );
    assert_eq!((spec.mask_token_id, spec.head_dim), (154_856, 64));
    assert_eq!(spec.rope_theta, Some(8.0e6));
    for (key, value) in [
        ("sample_from_anchor", json!(true)),
        ("selector_top_k", json!(8)),
        ("aux_hidden_state_layer_ids", json!([0, 5])),
    ] {
        let mut cfg = config();
        cfg[key] = value;
        assert!(DFlash2Spec::from_safetensors_config(&cfg).is_err(), "{key}");
    }
    let mut cfg = config();
    cfg["transformer_layer_config"]["layer_types"] = json!(["full_attention"]);
    assert!(DFlash2Spec::from_safetensors_config(&cfg).is_err());
}

#[test]
fn every_card_gets_its_part_in_int8() {
    const TP: usize = 3;
    let dir = drafter("int8");
    let out = dir.0.join("out");
    let options = DrafterPackOptions {
        tp_size: TP,
        words_from: &dir.0.join("target"),
        dedup_replicated: false,
        checksum: true,
    };
    let summary = pack_dflash2_drafter(&dir.0, &out, &options).unwrap();
    assert!(summary.has_dflash2 && summary.tp_size == TP);
    let shapes = shapes();
    let source = |name: &str| {
        let name = format!("{name}.weight");
        let shape = &shapes.iter().find(|(n, _)| *n == name).unwrap().1;
        (shape.clone(), values(&name, shape.iter().product()))
    };
    // 127 steps cover the largest value of a group, so an error of half a step stays below this.
    let close = |got: &[f32], want: &[f32], what: &str| {
        assert_eq!(got.len(), want.len(), "{what}");
        let worst = got
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(worst < 5.0e-4, "{what}: off by {worst}");
    };
    for r in 0..TP {
        let file = OnecwFile::open(&out.join(format!("rank{r}.1cw"))).unwrap();
        for name in [
            "fc",
            "layers.0.attention_conv.kernel_projection",
            "layers.0.mlp_conv.kernel_projection",
        ] {
            let ((shape, want), (got_shape, got)) = (source(name), matrix(&file, name));
            // 96 rows of a convolution become 128.
            assert_eq!(got_shape, [shape[0].next_multiple_of(64), shape[1]]);
            let factor = if name == "fc" { 16.0 } else { 1.0 };
            let got: Vec<f32> = got[..want.len()].iter().map(|v| v * factor).collect();
            close(&got, &want, name);
        }
        for name in ["q_proj", "k_proj", "v_proj"] {
            let name = format!("layers.0.self_attn.{name}");
            let ((shape, want), (got_shape, got)) = (source(&name), matrix(&file, &name));
            let rows = shape[0] / TP;
            assert_eq!(got_shape, [rows.next_multiple_of(64), HIDDEN]);
            let own = &want[r * rows * HIDDEN..(r + 1) * rows * HIDDEN];
            close(&got[..own.len()], own, &name);
        }
        for name in ["layers.0.self_attn.o_proj", "layers.0.mlp.down_proj"] {
            let ((shape, want), (got_shape, got)) = (source(name), matrix(&file, name));
            let cols = shape[1] / TP;
            assert_eq!(got_shape, [HIDDEN, cols]);
            let own: Vec<f32> = want
                .chunks(shape[1])
                .flat_map(|row| row[r * cols..(r + 1) * cols].to_vec())
                .collect();
            close(&got, &own, name);
        }
        let (shape, got) = matrix(&file, "layers.0.mlp.gate_up_proj");
        assert_eq!(shape, [2 * WIDTH / TP, HIDDEN]);
        let half = WIDTH / TP * HIDDEN;
        for (i, name) in ["gate_proj", "up_proj"].iter().enumerate() {
            let want = source(&format!("layers.0.mlp.{name}")).1;
            close(
                &got[i * half..(i + 1) * half],
                &want[r * half..(r + 1) * half],
                name,
            );
        }
        // 100 words become 192 rows, the empty ones on the last card.
        let table = "candidate_selector.successor_codebook";
        let key = format!("dflash2.{table}");
        assert_eq!(file.tensor(&key).unwrap().shape, [64, 8]);
        let got = decode_f16(&file.read_tensor_bytes(&key).unwrap().unwrap());
        let mut want = values(table, WORDS * 8);
        want.resize(192 * 8, 0.0);
        assert_eq!(got, want[r * 64 * 8..(r + 1) * 64 * 8]);
        let meta = file.read_tensor_bytes("dflash2.meta").unwrap().unwrap();
        assert_eq!(decode_i32(&meta)[11..17], [5, 81, 87, 93, 99, 105]);
    }
    let words = OnecwFile::open(&out.join(WORD_TABLE_FILE)).unwrap();
    let key = "embed_tokens.weight";
    assert_eq!(
        words.tensor(key).unwrap().shape,
        [WORDS as i64, HIDDEN as i64]
    );
    let got = decode_f16(&words.read_tensor_bytes(key).unwrap().unwrap());
    assert_eq!(got, values(WORD_TABLE_KEYS[0], WORDS * HIDDEN));
}

#[test]
fn cards_that_cannot_share_the_work_are_refused() {
    let dir = drafter("refused");
    let words = dir.0.join("target");
    let pack = |tp_size: usize, words_from: &Path| {
        let options = DrafterPackOptions {
            tp_size,
            words_from,
            dedup_replicated: true,
            checksum: false,
        };
        pack_dflash2_drafter(&dir.0, &dir.0.join("out"), &options)
    };
    // Three key heads do not go over two cards.
    assert!(pack(2, &words).is_err());
    let drafter_itself = dir.0.join("model.safetensors");
    assert!(pack(1, &drafter_itself).is_err());
    assert!(pack(1, &words).is_ok());
}
