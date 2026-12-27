// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — GLM-5.4 packer tests on a small model whose every byte is known, and on real layers.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

use super::*;
use crate::fitq_folder::tests::{Stored, Tensor, write_folder, write_safetensors};
use crate::gguf_dequant::{bf16_to_f32, f32_to_f16};
use crate::onecw_writer::OnecwFile;
use crate::pack_dflash2_int8::WORD_TABLE_FILE;
use crate::pack_ops::fp8_e4m3_to_f32;
use crate::pack_sm8::tests::unpack;

const HIDDEN: usize = 256;
const HEADS: usize = 5;
const MOE: usize = 384;
const DENSE: usize = 768;
const EXPERTS: usize = 16;
/// Values of a head's query, and of its key and value in `kv_b`.
const QUERY: usize = 64;
const KEY_VALUE: usize = 96;
/// This matrix stays in eight bits.
const LOSES_IN_SIX_BITS: &str = ".1.self_attn.o_proj.weight";
const INDEX_HEADS: usize = 16;
const VOCAB: usize = 100;
const LAYERS: usize = 4;
/// Name, id in the kernels, bytes per tile and unit of the codes that a layer can mix.
const CODES: [(&str, u64, usize, f64); 5] = [
    ("fq2", 7, 64, 0.125_244_855_880_737_3),
    ("fq2p5", 8, 80, 0.13025465607643127),
    ("fq3", 9, 96, 0.14904826879501343),
    ("fq3p5", 3, 112, 0.14546477794647217),
    ("fq4", 4, 128, 0.12019883841276169),
];
const PREFIX: &str = "model.language_model.layers";

/// Bytes that depend on the tensor and the position in it.
fn bytes(name: &str, n: usize) -> Vec<u8> {
    let seed = name
        .bytes()
        .fold(7usize, |h, b| h * 31 % 65_521 + b as usize);
    (0..n)
        .map(|at| (seed + at * 167 + at / 251) as u8)
        .collect()
}

/// Positive BF16 numbers around one.
fn bf16(name: &str, n: usize) -> Vec<u8> {
    let values = bytes(name, n).into_iter();
    values
        .flat_map(|b| (0x3F00u16 | u16::from(b & 0x7F)).to_le_bytes())
        .collect()
}

/// The code of an expert's gate and up, and the one of its down.
fn codes(l: usize, e: usize) -> [usize; 2] {
    [(l + e) % 5, (l + 2 * e + 1) % 5]
}

fn released(name: &str, dtype: &'static str, shape: &[usize]) -> Stored {
    let n = shape.iter().product();
    let data = match dtype {
        "U8" if name.ends_with("_inv") => bytes(name, n).iter().map(|b| 100 + b % 20).collect(),
        // A few large numbers among many small ones, which six bits cannot say.
        "F8_E4M3" | "U8" if name.ends_with(LOSES_IN_SIX_BITS) => {
            (bytes(name, n).iter().enumerate())
                .map(|(i, b)| if i % 32 == 0 { 0x7E } else { 0x50 | b & 0x87 })
                .collect()
        }
        // 0x7F is not a number.
        "F8_E4M3" | "U8" => bytes(name, n)
            .into_iter()
            .map(|b| b ^ u8::from(b & 0x7F == 0x7F))
            .collect(),
        "F32" => bytes(name, n)
            .into_iter()
            .flat_map(|b| (35.5f32 + f32::from(b) / 1000.0).to_le_bytes())
            .collect(),
        _ => bf16(name, n),
    };
    (name.into(), dtype, shape.to_vec(), data)
}

fn row_scales(name: &str, rows: usize) -> Vec<f32> {
    let values = bytes(name, rows).into_iter();
    values.map(|b| 0.01 + f32::from(b) / 10_000.0).collect()
}

fn packed(name: String, shape: [usize; 2], code: usize, sign_in: &str, rot_in: usize) -> Tensor {
    let (code, _, tile, unit) = CODES[code];
    let scales = row_scales(&name, shape[0]).into_iter();
    let scales = scales.flat_map(f32::to_le_bytes);
    let record = json!({"kind": "packed", "shape": shape, "code": code, "unit": unit, "effort": "1x",
        "rot_in": rot_in, "rot_out": 128, "sign_in": sign_in, "tile_order": "input_major"});
    let parts = vec![
        (
            "streams",
            bytes(&name, shape[0] / 16 * (shape[1] / 16) * tile),
        ),
        ("s_row", scales.collect()),
        (
            "out_signs",
            bytes(&format!("{name}.s"), shape[0].div_ceil(32) * 4),
        ),
    ];
    (name, record, parts)
}

fn signs(name: &str, n: usize, block: usize) -> Tensor {
    let record = json!({"kind": "signs", "shape": [n], "n": n, "block": block});
    let bits = bytes(name, n.div_ceil(32) * 4);
    (name.into(), record, vec![("bits", bits)])
}

/// Everything of a layer but its routed experts.
fn released_tensors(l: usize) -> Vec<Stored> {
    let p = format!("{PREFIX}.{l}");
    let mut out = Vec::new();
    // The release names its codes F8_E4M3, files that went through other tools U8.
    let codes = if l == 1 { "U8" } else { "F8_E4M3" };
    let mut fp8 = |name: &str, rows: usize, cols: usize| {
        let name = format!("{p}.{name}.weight");
        let scales = format!("{name}_scale_inv");
        out.push(released(&name, codes, &[rows, cols]));
        out.push(released(&scales, "U8", &[rows, cols / 32]));
    };
    fp8("self_attn.q_a_proj", 64, HIDDEN);
    fp8("self_attn.q_b_proj", HEADS * QUERY, 64);
    fp8("self_attn.kv_a_proj_with_mqa", 96, HIDDEN);
    fp8("self_attn.kv_b_proj", HEADS * KEY_VALUE, 64);
    fp8("self_attn.o_proj", HIDDEN, HEADS * 64);
    if l != 2 {
        fp8("self_attn.indexer.wk", 32, HIDDEN);
        fp8("self_attn.indexer.wq_b", INDEX_HEADS * 32, 64);
    }
    let (ffn, inter) = if l == 0 {
        ("mlp", DENSE)
    } else {
        ("mlp.shared_experts", MOE)
    };
    fp8(&format!("{ffn}.gate_proj"), inter, HIDDEN);
    fp8(&format!("{ffn}.up_proj"), inter, HIDDEN);
    fp8(&format!("{ffn}.down_proj"), HIDDEN, inter);
    let mut bf16 = |name: &str, shape: &[usize]| {
        out.push(released(&format!("{p}.{name}"), "BF16", shape));
    };
    bf16("input_layernorm.weight", &[HIDDEN]);
    bf16("post_attention_layernorm.weight", &[HIDDEN]);
    bf16("self_attn.q_a_layernorm.weight", &[64]);
    bf16("self_attn.kv_a_layernorm.weight", &[64]);
    if l != 2 {
        bf16("self_attn.indexer.k_norm.weight", &[32]);
        bf16("self_attn.indexer.k_norm.bias", &[32]);
        let shape = [INDEX_HEADS, HIDDEN];
        bf16("self_attn.indexer.weights_proj.weight", &shape);
    }
    if l > 0 {
        bf16("mlp.gate.weight", &[EXPERTS, HIDDEN]);
        let bias = format!("{p}.mlp.gate.e_score_correction_bias");
        out.push(released(&bias, "F32", &[EXPERTS]));
    }
    out
}

fn expert_tensors(l: usize) -> Vec<Tensor> {
    let shared = format!("L{l}.in.mlp.experts.gate_up");
    let mut out = vec![signs(&shared, HIDDEN, 256)];
    for e in 0..EXPERTS {
        let (x, down) = (
            format!("{PREFIX}.{l}.mlp.experts.{e}"),
            format!("L{l}.in.mlp.experts.{e}.down"),
        );
        let [gate_up_code, down_code] = codes(l, e);
        let gate_up = [2 * MOE, HIDDEN];
        out.push(signs(&down, MOE, 128));
        out.push(packed(
            format!("{x}.gate_up"),
            gate_up,
            gate_up_code,
            &shared,
            256,
        ));
        out.push(packed(
            format!("{x}.down"),
            [HIDDEN, MOE],
            down_code,
            &down,
            128,
        ));
    }
    out
}

struct Folder(PathBuf);

impl Folder {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!("glm-pack-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(path.join(RELEASED)).unwrap();
        Self(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The routed experts of two layers in one file and of the third in another.
fn write_experts(dir: &Path, change: impl FnOnce(&mut Vec<Tensor>)) {
    let mut first: Vec<_> = (1..3).flat_map(expert_tensors).collect();
    change(&mut first);
    write_folder(dir, &[first, expert_tensors(3)]);
}

fn model(tag: &str) -> Folder {
    let dir = Folder::new(tag);
    let text = json!({"num_hidden_layers": LAYERS, "hidden_size": HIDDEN, "vocab_size": VOCAB,
        "num_attention_heads": HEADS, "q_lora_rank": 64, "kv_lora_rank": 64, "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 32, "v_head_dim": 64, "index_n_heads": INDEX_HEADS, "index_head_dim": 32,
        "first_k_dense_replace": 1, "intermediate_size": DENSE, "moe_intermediate_size": MOE,
        "n_routed_experts": EXPERTS, "loop_prelude_layers": 1, "loop_layers": 2, "loop_cycles": 2});
    let config = json!({"architectures": ["GlmLoopForConditionalGeneration"], "model_type": "glm_loop",
        "text_config": text});
    fs::write(dir.0.join("config.json"), config.to_string()).unwrap();
    let path = |file: &str| dir.0.join(RELEASED).join(file);
    for l in 0..LAYERS {
        let file = path(&format!("layer_{l:03}.safetensors"));
        write_safetensors(&file, &released_tensors(l));
    }
    let ends = [
        (
            "model.language_model.embed_tokens.weight",
            vec![VOCAB, HIDDEN],
        ),
        ("model.language_model.norm.weight", vec![HIDDEN]),
        ("lm_head.weight", vec![VOCAB, HIDDEN]),
        ("loop_region_gate_1_0.weight", vec![1, HIDDEN]),
        ("loop_region_gate_1_0.bias", vec![1]),
        ("loop_region_gate_1_1.weight", vec![1, HIDDEN]),
        ("loop_region_gate_1_1.bias", vec![1]),
    ];
    let ends = ends.map(|(name, shape)| released(name, "BF16", &shape));
    write_safetensors(&path("ends.safetensors"), &ends);
    write_experts(&dir.0, |_| ());
    dir
}

fn options(tp: usize, pp: usize, stage: usize, split: &str) -> GlmLoopPackOptions {
    GlmLoopPackOptions {
        tp_size: tp,
        pp_size: pp,
        pp_stage: stage,
        layer_split: Some(split.into()),
        choices: GlmLoopChoices::default(),
        dedup_replicated: true,
        checksum: true,
        allow_zeroed_experts: false,
    }
}

fn ranks(dir: &Path, tp: usize) -> Vec<OnecwFile> {
    (0..tp)
        .map(|r| OnecwFile::open(&dir.join(format!("rank{r}.1cw"))).unwrap())
        .collect()
}

fn get(file: &OnecwFile, name: &str) -> (Vec<usize>, Vec<u8>) {
    let meta = file
        .tensor(name)
        .unwrap_or_else(|| panic!("no tensor {name}"));
    let shape = meta.shape.iter().map(|&d| d as usize).collect();
    (shape, file.read_tensor_bytes(name).unwrap().unwrap())
}

/// A tensor as it was written, by its name behind the layer.
fn source(l: usize, name: &str) -> &'static [u8] {
    static ALL: OnceLock<HashMap<String, Vec<u8>>> = OnceLock::new();
    let all = ALL.get_or_init(|| {
        (0..LAYERS)
            .flat_map(released_tensors)
            .map(|t| (t.0, t.3))
            .collect()
    });
    &all[&format!("{PREFIX}.{l}.{name}")]
}

/// A rank's rows of the output head, as its kernel reads them.
fn head_rows(f: &OnecwFile) -> Vec<f32> {
    let (shape, codes) = get(f, "lm_head.qweight");
    assert_eq!(shape, [64, HIDDEN]);
    unpack(&codes, &get(f, "lm_head.scales").1, 64, HIDDEN)
}

fn u16_at(bytes: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])
}

fn bit(bits: &[u8], i: usize) -> bool {
    bits[i / 8] >> (i % 8) & 1 == 1
}

fn meta(file: &OnecwFile, l: usize) -> Vec<i32> {
    let (_, raw) = get(file, &format!("layers.{l}.ffn.experts.fitq_meta"));
    let words = raw.as_chunks::<4>().0;
    words.iter().map(|w| i32::from_le_bytes(*w)).collect()
}

/// Checks every tile and scale of one expert matrix in the file of a rank, which holds `part(e)` of every expert: the
/// first column and the width.
fn check_expert(
    f: &OnecwFile,
    l: usize,
    e: usize,
    role: usize,
    part: impl Fn(usize) -> (usize, usize),
) {
    let (first, width) = part(e);
    let most = (0..EXPERTS).map(|e| part(e).1).max().unwrap();
    let (matrix, to) = [("gate_up", "w1"), ("gate_up", "w3"), ("down", "w2")][role];
    let down = role == 2;
    let name = format!("{PREFIX}.{l}.mlp.experts.{e}.{matrix}");
    let (_, id, tile, unit) = CODES[codes(l, e)[usize::from(down)]];
    let get = |what: &str| get(f, &format!("layers.{l}.ffn.experts.fitq_{what}"));
    // The tiles of an expert start behind those of the experts before it.
    let tiles_of = |e: usize| HIDDEN / 16 * (part(e).1 / 16);
    let bytes_of = |e: usize| CODES[codes(l, e)[usize::from(down)]].2 * tiles_of(e);
    let start: usize = (0..e).map(bytes_of).sum();
    let (shape, starts) = get("starts");
    assert_eq!(shape, [EXPERTS, 3]);
    let found = u64::from_le_bytes(starts.as_chunks::<8>().0[3 * e + role]);
    let missing = ((most - width) / 128) as u64;
    assert_eq!(found, missing << 60 | id << 56 | start as u64, "{name}");
    let (shape, data) = get(&format!("{to}.trellis"));
    assert_eq!(shape, [(0..EXPERTS).map(bytes_of).sum::<usize>()]);
    // Outputs of the file's matrix, the first of them that this rank reads and how many.
    let (outputs, skip, count) = match role {
        2 => (HIDDEN, 0, HIDDEN),
        _ => (2 * MOE, role * MOE + first, width),
    };
    let first_input = if down { first / 16 } else { 0 };
    let written = bytes(&name, 2 * MOE / 16 * (HIDDEN / 16) * tile);
    for input in 0..tiles_of(e) / (count / 16) {
        for output in 0..count / 16 {
            let to = start + (input * count / 16 + output) * tile;
            let from = ((first_input + input) * outputs / 16 + skip / 16 + output) * tile;
            assert_eq!(
                data[to..to + tile],
                written[from..from + tile],
                "{name} tile {input},{output}"
            );
        }
    }
    let signs = |name: &str, n: usize| bytes(name, n.div_ceil(32) * 4);
    // Rows of narrower experts end with zeros.
    let (shape, svh) = get(&format!("{to}.svh"));
    let row_len = if down { HIDDEN } else { most };
    assert_eq!(shape, [EXPERTS, row_len]);
    let rest = e * row_len + count..(e + 1) * row_len;
    assert!(rest.into_iter().all(|i| u16_at(&svh, i) == 0));
    let negative = signs(&format!("{name}.s"), outputs);
    let scales = row_scales(&name, outputs);
    for i in 0..count {
        let scale = scales[skip + i] * (unit as f32 / 0.125);
        let sign = u16::from(bit(&negative, skip + i)) << 15;
        assert_eq!(u16_at(&svh, e * row_len + i), f32_to_f16(scale) | sign);
    }
    let (key, n, offset, row) = match role {
        2 => (format!("L{l}.in.mlp.experts.{e}.down"), width, first, e),
        _ => (format!("L{l}.in.mlp.experts.gate_up"), HIDDEN, 0, 0),
    };
    let (shape, suh) = get(if down { "w2.suh" } else { "w1.suh" });
    let row_len = if down { most } else { n };
    assert_eq!(shape, [if down { EXPERTS } else { 1 }, row_len]);
    let negative = signs(&key, if down { MOE } else { HIDDEN });
    for i in 0..n {
        let want = if bit(&negative, offset + i) {
            0xBC00
        } else {
            0x3C00
        };
        assert_eq!(u16_at(&suh, row * row_len + i), want, "{key} {i}");
    }
}

#[test]
fn every_tile_and_weight_lands_where_the_kernels_read_it() {
    check_pack("layout", SIX_BIT_LOSS);
}

#[test]
fn dense_matrices_can_stay_in_eight_bits() {
    check_pack("eight-bits", 0.0);
}

#[test]
fn a_stage_can_take_six_bits_everywhere() {
    check_pack("six-bits", 1.0);
}

fn check_pack(name: &str, dense_loss: f64) {
    let dir = model(name);
    let out = dir.0.join("out");
    let six = dense_loss > 0.0;
    let options = |tp, pp, stage, split: &str| {
        let mut options = options(tp, pp, stage, split);
        options.choices.dense_loss = Some(dense_loss);
        options
    };
    // Two ranks: 5 heads as 3 + 2 and 384 columns as 256 + 128, changing sides with every layer, and with every
    // routed expert.
    let summary = pack_glm_loop_stage(&dir.0, &out, &options(2, 1, 0, "4")).unwrap();
    assert_eq!((summary.tp_size, summary.pp_size), (2, 1));
    let files = ranks(&out, 2);
    for l in 1..LAYERS {
        for (r, f) in files.iter().enumerate() {
            let part = |e| fitq_block_shard(MOE, r, 2, l + wide_turn(e, 2)).unwrap();
            assert_eq!(part(0).1, if (r + l) % 2 == 0 { 256 } else { 128 });
            for (e, role) in (0..EXPERTS).flat_map(|e| [(e, 0), (e, 1), (e, 2)]) {
                check_expert(f, l, e, role, part);
            }
            let meta = meta(f, l);
            assert_eq!(meta[..8], [256, 10, 10, 10, 256, 128, 128, 1]);
            assert_eq!(meta[11..14], [0.125f32.to_bits() as i32; 3]);
        }
    }
    for l in 0..LAYERS {
        let heads = |r: usize| {
            if (r + l).is_multiple_of(2) {
                (0, 3)
            } else {
                (3, 2)
            }
        };
        let (from, inter) = if l == 0 {
            ("mlp", DENSE)
        } else {
            ("mlp.shared_experts", MOE)
        };
        let to = if l == 0 { "ffn" } else { "ffn.shared_experts" };
        for (r, f) in files.iter().enumerate() {
            let (h0, h) = heads(r);
            let q_b = [("self_attn.q_b_proj".to_string(), h0 * QUERY)];
            check_tiles(f, l, "attn.wq_b", &q_b, 64, [h * QUERY, 64], 0, six);
            // The loader rounds it again, after a transform.
            let kv_b = [("self_attn.kv_b_proj".to_string(), h0 * KEY_VALUE)];
            check_tiles(f, l, "attn.wkv_b", &kv_b, 64, [h * KEY_VALUE, 64], 0, false);
            let (m0, m) = fitq_block_shard(MOE, r, 2, l).unwrap();
            let (m0, m) = (m0 * inter / MOE, m * inter / MOE);
            let gate_up = ["gate", "up"].map(|half| (format!("{from}.{half}_proj"), m0));
            let to_gate_up = format!("{to}.gate_up_proj");
            check_tiles(f, l, &to_gate_up, &gate_up, HIDDEN, [2 * m, HIDDEN], 0, six);
            let down = [(format!("{from}.down_proj"), 0)];
            check_tiles(
                f,
                l,
                &format!("{to}.down_proj"),
                &down,
                inter,
                [HIDDEN, m],
                m0,
                six,
            );
            let out = [("self_attn.o_proj".to_string(), 0)];
            let shape = [HIDDEN, h * 64];
            let six = six && (l != 1 || dense_loss == 1.0);
            check_tiles(f, l, "attn.wo", &out, HEADS * 64, shape, h0 * 64, six);
        }
        // What both ranks hold, only the first file has.
        let f = &files[0];
        for (to, from, n) in [
            ("attn.wq_a", "self_attn.q_a_proj", 64),
            ("attn.wkv", "self_attn.kv_a_proj_with_mqa", 96),
        ] {
            let from = [(from.to_string(), 0)];
            check_tiles(f, l, to, &from, HIDDEN, [n, HIDDEN], 0, six);
        }
        if l != 0 {
            check_planes(f, l, "ffn.gate", "mlp.gate", EXPERTS);
        }
        if l != 2 {
            let (to, from) = (
                "attn.indexer.weights_proj",
                "self_attn.indexer.weights_proj",
            );
            check_planes(f, l, to, from, INDEX_HEADS);
            // What finds the rows stays as released.
            for (name, n, k) in [("wk", 32, HIDDEN), ("wq_b", INDEX_HEADS * 32, 64)] {
                let from = [(format!("self_attn.indexer.{name}"), 0)];
                let to = format!("attn.indexer.{name}");
                check_tiles(f, l, &to, &from, k, [n, k], 0, false);
            }
        }
    }
}

/// Every number of a matrix in tiles. `from` names one matrix or the two whose rows take turns by 16, and the first
/// row of this rank; `skip` columns belong to other ranks.
#[allow(clippy::too_many_arguments)]
fn check_tiles(
    file: &OnecwFile,
    l: usize,
    to: &str,
    from: &[(String, usize)],
    from_cols: usize,
    [rows, cols]: [usize; 2],
    skip: usize,
    six_bits: bool,
) {
    let (shape, data) = get(file, &format!("layers.{l}.{to}.weight"));
    let (tile_bytes, layout) = match six_bits {
        true => (1600, "fp6_tiles"),
        false => (2112, "fp8_tiles"),
    };
    let bytes = rows / 32 * (cols / 64) * tile_bytes;
    assert_eq!((shape, data.len()), (vec![rows, cols], bytes), "{to}");
    let meta = file.tensor(&format!("layers.{l}.{to}.weight")).unwrap();
    assert_eq!(meta.layout, layout);
    for row in 0..rows {
        let (tile, r) = (row / 32, row % 32);
        let (name, first, from_row) = match from {
            [(name, first)] => (name, first, row),
            [a, b] => {
                let (name, first) = if r < 16 { a } else { b };
                (name, first, tile * 16 + r % 16)
            }
            _ => unreachable!(),
        };
        let name = format!("{name}.weight");
        let (codes, scales) = (source(l, &name), source(l, &format!("{name}_scale_inv")));
        for col in 0..cols {
            let block = (tile * cols / 64 + col / 64) * tile_bytes;
            let at = (first + from_row) * from_cols + skip + col;
            let (c, scale) = (
                col % 64,
                data[block + tile_bytes - 64 + r * 2 + col % 64 / 32],
            );
            if !six_bits {
                let got = (data[block + r * 64 + c], scale);
                assert_eq!(got, (codes[at], scales[at / 32]), "{to} {row},{col}");
                continue;
            }
            let four = &data[block + r * 48 + c / 4 * 3..][..3];
            let four = u32::from_le_bytes([four[0], four[1], four[2], 0]);
            let code = four >> (6 * (c % 4)) & 63;
            assert_eq!(code >> 5, u32::from(codes[at] >> 7), "{to} {row},{col}");
            let (e, f) = (code >> 3 & 3, code & 7);
            let size = if e == 0 { f } else { (8 + f) << (e - 1) };
            let power = |e: u8| 2f32.powi(i32::from(e) - 127);
            let was = fp8_e4m3_to_f32(codes[at] & 0x7F) * power(scales[at / 32]);
            // Half of the step between the numbers next to it, or the largest one instead of one a bit larger.
            let (unit, room) = (power(scale) / 8.0, f32::from(1u8 << e.max(1)) / 4.0);
            let off = (size as f32 * unit - was).abs() / unit;
            assert!(off <= room || size == 60 && off <= 4.0, "{to} {row},{col}");
        }
    }
}

/// A BF16 matrix whose tiles hold 16 rows of a first plane over the same rows of a second one.
fn check_planes(file: &OnecwFile, l: usize, to: &str, from: &str, rows: usize) {
    let (shape, data) = get(file, &format!("layers.{l}.{to}.weight"));
    assert_eq!(shape, [2 * rows, HIDDEN]);
    let want = source(l, &format!("{from}.weight"));
    let value = |row: usize, col: usize| {
        let block = (row / 32 * (HIDDEN / 64) + col / 64) * 2112;
        let scale = data[block + 2048 + row % 32 * 2 + col % 64 / 32];
        let code = data[block + row % 32 * 64 + col % 64];
        fp8_e4m3_to_f32(code) * 2f32.powi(i32::from(scale) - 127)
    };
    for row in 0..rows {
        for col in 0..HIDDEN {
            let first = row / 16 * 32 + row % 16;
            let at = (row * HIDDEN + col) * 2;
            let want =
                f32::from_bits(u32::from(u16::from_le_bytes([want[at], want[at + 1]])) << 16);
            assert_eq!(
                value(first, col) + value(first + 16, col),
                want,
                "{to} {row},{col}"
            );
        }
    }
}

#[test]
fn the_wide_part_of_an_expert_goes_where_memory_is_left() {
    let split = MoeSplit {
        widths: vec![1152, 896],
        card_gib: Some(vec![32, 28]),
    };
    // The first stage of GLM-5.4: 3 dense layers, then 15 with 256 experts of 2.5, 3 and 2.5 bits.
    let costs: Vec<usize> = (0..18)
        .map(|l| 6144 * if l < 3 { 18 } else { 256 * 256 / 256 + 3 })
        .collect();
    let layers = split.by_layer(&costs).unwrap();
    assert_eq!(layers[0], [1152, 896]);
    let with = |widths: [usize; 2]| layers[3..].iter().filter(|w| w[..] == widths).count();
    assert_eq!([with([1152, 896]), with([1024, 1024])], [10, 5]);
    let used = |r: usize| -> usize { layers.iter().zip(&costs).map(|(w, c)| w[r] * c).sum() };
    let apart = (used(0) - used(1)).abs_diff(4 << 30);
    assert!(
        apart < 256 * costs[17],
        "the cards end up {apart} bytes apart"
    );
    let fixed = MoeSplit {
        card_gib: None,
        ..split.clone()
    };
    assert!(
        fixed
            .by_layer(&costs)
            .unwrap()
            .iter()
            .all(|w| w == &[1152, 896])
    );
    let wrong = MoeSplit {
        card_gib: Some(vec![32]),
        ..split
    };
    assert!(wrong.by_layer(&costs).is_err());
}

#[test]
fn every_rank_gets_as_much_work() {
    // The widest part of the shared expert counts like those of an eighth to a twentieth of the routed ones.
    let mut wide = [0; 3];
    for e in 0..256 {
        wide[wide_turn(e, 3)] += 1;
    }
    assert_eq!(wide, [70, 93, 93]);
    assert!((0..100).all(|e| wide_turn(e, 1) == 0 && wide_turn(e, 2) < 2));
}

#[test]
fn router_bias_keeps_full_precision_and_ends_are_placed() {
    let dir = model("ends");
    let (first, last) = (dir.0.join("s0"), dir.0.join("s1"));
    // Different numbers of ranks per stage; the first one with cards of different size.
    let mut opts = options(2, 2, 0, "1,3");
    opts.choices.moe_split = Some(MoeSplit {
        widths: vec![256, 128],
        card_gib: None,
    });
    pack_glm_loop_stage(&dir.0, &first, &opts).unwrap();
    pack_glm_loop_stage(&dir.0, &last, &options(3, 2, 1, "1,3")).unwrap();
    let (a, b) = (ranks(&first, 2), ranks(&last, 3));
    assert_eq!(get(&a[0], "layers.0.ffn.down_proj.weight").0, [HIDDEN, 512]);
    assert_eq!(get(&a[1], "layers.0.ffn.down_proj.weight").0, [HIDDEN, 256]);
    let words = OnecwFile::open(&first.join(WORD_TABLE_FILE)).unwrap();
    assert_eq!(get(&words, "embed_tokens.weight").0, [VOCAB, HIDDEN]);
    assert!(!a[0].has_tensor("embed_tokens.weight") && !last.join(WORD_TABLE_FILE).exists());
    assert!(!a[0].has_tensor("norm.weight") && !a[0].has_tensor("loop_gates.0.weight"));
    for name in ["norm.weight", "loop_gates.0.weight", "loop_gates.1.bias"] {
        assert!(b[0].has_tensor(name), "{name}");
    }
    let (_, bias) = get(&b[0], "layers.3.ffn.gate.bias");
    assert_eq!(bias, source(3, "mlp.gate.e_score_correction_bias"));
    // Layers without their own search have no search weights.
    assert!(b[0].has_tensor("layers.1.attn.indexer.wk.weight"));
    assert!(!b[0].has_tensor("layers.2.attn.indexer.wk.weight"));
    // 100 words padded to 192 for three ranks.
    let head: Vec<f32> = b.iter().flat_map(head_rows).collect();
    let (words, padding) = head.split_at(VOCAB * HIDDEN);
    assert!(padding.len() == 92 * HIDDEN && padding.iter().all(|&v| v == 0.0));
    let from = bf16("lm_head.weight", VOCAB * HIDDEN);
    for (v, from) in words.iter().zip(from.as_chunks::<2>().0) {
        assert!((v - bf16_to_f32(u16::from_le_bytes(*from))).abs() < 1.0 / 250.0);
    }
    let config: Value =
        serde_json::from_slice(&fs::read(last.join("config.json")).unwrap()).unwrap();
    assert_eq!(config["text_config"]["unpadded_vocab_size"], json!(VOCAB));
    let info: Value =
        serde_json::from_slice(&fs::read(last.join("stage_info.json")).unwrap()).unwrap();
    assert_eq!(
        (&info["start_layer"], &info["end_layer"]),
        (&json!(1), &json!(4))
    );
    assert_eq!(info["expert_weights_sha256"], json!("1".repeat(64)));
}

#[test]
fn bad_splits_and_damaged_layers_are_refused() {
    let dir = model("refuse");
    let out = dir.0.join("out");
    let fail = |opts: &GlmLoopPackOptions| {
        format!(
            "{:#}",
            pack_glm_loop_stage(&dir.0, &out, opts).err().unwrap()
        )
    };
    assert!(fail(&options(2, 2, 0, "2,2")).contains("inside the loop"));
    let mut opts = options(2, 1, 0, "4");
    opts.choices.moe_split = Some(MoeSplit {
        widths: vec![256, 256],
        card_gib: None,
    });
    assert!(fail(&opts).contains("add up to 384"));
    // An expert whose up the encoder zeroed.
    write_experts(&dir.0, |tensors| {
        let lost = tensors.iter_mut().find(|t| t.0.ends_with("1.gate_up"));
        let scales = &mut lost.unwrap().2[1].1;
        let zeros = 2f32.powi(-14).to_le_bytes().repeat(MOE);
        scales[4 * MOE..].copy_from_slice(&zeros);
    });
    let error = fail(&options(1, 1, 0, "4"));
    assert!(
        error.contains("experts.1.gate_up") && error.contains("only zeros"),
        "{error}"
    );
    let mut opts = options(1, 1, 0, "4");
    opts.allow_zeroed_experts = true;
    pack_glm_loop_stage(&dir.0, &out, &opts).unwrap();
    let info: Value =
        serde_json::from_slice(&fs::read(out.join("stage_info.json")).unwrap()).unwrap();
    assert_eq!(info["zeroed_expert_matrices"], json!(1));
    // A code without a kernel.
    write_experts(&dir.0, |tensors| tensors[2].1["code"] = json!("fq5"));
    assert!(fail(&options(1, 1, 0, "4")).contains("no kernel for the code 'fq5'"));
    // A flipped bit in a trellis.
    write_experts(&dir.0, |_| ());
    let path = dir.0.join("model-00001-of-00002.safetensors");
    let mut raw = fs::read(&path).unwrap();
    let at = raw.len() / 2;
    raw[at] ^= 1;
    fs::write(&path, raw).unwrap();
    assert!(fail(&options(1, 1, 0, "4")).contains("damaged"));
}

/// Packs a real layer: GLM_FITQ_DIR holds the model's folder with at least this layer, GLM_FITQ_OUT receives the
/// ranks, GLM_FITQ_LAYER names the layer (not the first or last).
#[test]
#[ignore = "needs a real layer file"]
fn a_real_layer_packs() {
    let var = |name: &str| std::env::var(name).unwrap();
    let layer: usize = var("GLM_FITQ_LAYER").parse().unwrap();
    let split = format!("{layer},1,{}", 77 - layer);
    let mut opts = options(var("GLM_FITQ_TP").parse().unwrap(), 3, 1, &split);
    if opts.tp_size == 2 {
        opts.choices.moe_split = Some(MoeSplit {
            widths: vec![1152, 896],
            card_gib: None,
        });
    }
    opts.allow_zeroed_experts = true;
    opts.checksum = false;
    let dir = PathBuf::from(var("GLM_FITQ_DIR"));
    let summary = pack_glm_loop_stage(&dir, Path::new(&var("GLM_FITQ_OUT")), &opts).unwrap();
    println!(
        "{:.1} s, {:.2} GB",
        summary.elapsed_s,
        summary.total_disk_bytes as f64 / 1e9
    );
}
