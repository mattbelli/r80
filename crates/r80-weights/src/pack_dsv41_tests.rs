// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Synthetic unit tests for DeepSeek-V4.1 PP-stage + DSpark5 `.1cw` packing.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use super::*;
use crate::fitq_folder::tests::{Tensor, write_folder_as};
use crate::onecw_writer::OnecwFile;
use crate::pack_dflash2_int8::WORD_TABLE_FILE;

struct TmpGuard(PathBuf);
impl TmpGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_v41_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TmpGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bf16(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}
fn f32b(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write_st(path: &Path, items: &[(String, &str, Vec<usize>, Vec<u8>)]) {
    let mut hdr = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dt, sh, b) in items {
        let s = payload.len();
        payload.extend_from_slice(b);
        hdr.insert(
            name.clone(),
            json!({"dtype": dt, "shape": sh, "data_offsets": [s, payload.len()]}),
        );
    }
    let hb = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    let mut f = File::create(path).unwrap();
    f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hb).unwrap();
    f.write_all(&payload).unwrap();
}

fn push_layer(items: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>, p: &str) {
    for s in [
        "attn_norm.weight",
        "ffn_norm.weight",
        "attn.q_norm.weight",
        "attn.kv_norm.weight",
    ] {
        items.push((format!("{p}.{s}"), "BF16", vec![32], bf16(&[1.0; 32])));
    }
    for hc in ["hc_attn", "hc_ffn"] {
        items.push((
            format!("{p}.{hc}_fn"),
            "BF16",
            vec![24, 32],
            bf16(&vec![0.5; 768]),
        ));
        items.push((format!("{p}.{hc}_base"), "F32", vec![24], f32b(&[1.0; 24])));
        items.push((format!("{p}.{hc}_scale"), "F32", vec![3], f32b(&[0.1; 3])));
    }
    for (name, r, c) in [
        ("attn.wq_a", 32, 32),
        ("attn.wkv", 32, 32),
        ("attn.wq_b", 64, 32),
        ("attn.wo_a", 64, 32),
        ("attn.wo_b", 32, 64),
    ] {
        items.push((
            format!("{p}.{name}.weight"),
            "F8_E4M3",
            vec![r, c],
            vec![0x38; r * c],
        ));
        items.push((
            format!("{p}.{name}.scale"),
            "F8_E8M0",
            vec![r / 16, c / 16],
            vec![127u8; (r / 16) * (c / 16)],
        ));
    }
    items.push((
        format!("{p}.attn.attn_sink"),
        "F32",
        vec![8],
        f32b(&[0.0; 8]),
    ));
    items.push((
        format!("{p}.ffn.gate.weight"),
        "BF16",
        vec![2, 32],
        bf16(&vec![1.0; 64]),
    ));
    items.push((
        format!("{p}.ffn.gate.bias"),
        "F32",
        vec![2],
        f32b(&[0.1, 0.2]),
    ));
    for (name, r, c) in [("w1", 64, 32), ("w3", 64, 32), ("w2", 32, 64)] {
        items.push((
            format!("{p}.ffn.shared_experts.{name}.weight"),
            "F8_E4M3",
            vec![r, c],
            vec![0x38; r * c],
        ));
        items.push((
            format!("{p}.ffn.shared_experts.{name}.scale"),
            "F8_E8M0",
            vec![r / 16, c / 16],
            vec![128u8; (r / 16) * (c / 16)],
        ));
    }
    // 2 MXFP4 experts: I_full=64, tp=2 -> inter_local=32, H=32 -> h_half=16, h_groups=1
    for e in 0..2 {
        let ep = format!("{p}.ffn.experts.{e}");
        items.push((
            format!("{ep}.w1.weight"),
            "U8",
            vec![64, 16],
            vec![0x22; 64 * 16],
        ));
        items.push((
            format!("{ep}.w1.scale"),
            "F8_E8M0",
            vec![64, 1],
            vec![127; 64],
        ));
        items.push((
            format!("{ep}.w3.weight"),
            "U8",
            vec![64, 16],
            vec![0x33; 64 * 16],
        ));
        items.push((
            format!("{ep}.w3.scale"),
            "F8_E8M0",
            vec![64, 1],
            vec![127; 64],
        ));
        items.push((
            format!("{ep}.w2.weight"),
            "U8",
            vec![32, 32],
            vec![0x44; 32 * 32],
        ));
        items.push((
            format!("{ep}.w2.scale"),
            "F8_E8M0",
            vec![32, 2],
            vec![127; 64],
        ));
    }
}

#[test]
fn pp_partition_defaults_and_custom_splits() {
    // 40-layer PP4 MUST default to [8, 12, 12, 8] to balance Stage 3's DSpark5 + LM head tail
    // and align KV/index boundaries at layers 8, 20, and 32.
    assert_eq!(
        resolve_pp_partition(40, 4, None).unwrap(),
        vec![8, 12, 12, 8]
    );
    assert_eq!(
        resolve_pp_partition(40, 4, Some("   ")).unwrap(),
        vec![8, 12, 12, 8]
    );
    let default_ranges: Vec<(usize, usize)> = (0..4)
        .map(|s| compute_stage_layer_range(40, 4, s, None).unwrap())
        .collect();
    assert_eq!(default_ranges, vec![(0, 8), (8, 20), (20, 32), (32, 40)]);

    // Explicit --layer-split overrides remain preserved.
    assert_eq!(
        resolve_pp_partition(40, 4, Some("10,10,10,10")).unwrap(),
        vec![10, 10, 10, 10]
    );
    assert_eq!(
        resolve_pp_partition(40, 4, Some("9,11,12,8")).unwrap(),
        vec![9, 11, 12, 8]
    );
    let override_ranges: Vec<(usize, usize)> = (0..4)
        .map(|s| compute_stage_layer_range(40, 4, s, Some("10,10,10,10")).unwrap())
        .collect();
    assert_eq!(override_ranges, vec![(0, 10), (10, 20), (20, 30), (30, 40)]);

    // Invalid overrides must fail closed.
    assert!(resolve_pp_partition(40, 4, Some("8,8,8,8")).is_err());
    assert!(resolve_pp_partition(40, 4, Some("10,10,20")).is_err());
    assert!(resolve_pp_partition(40, 4, Some("0,14,14,12")).is_err());
    assert!(compute_stage_layer_range(40, 4, 4, None).is_err());
}

#[test]
fn synthetic_dsv41_stage_and_dspark5_pack_tp2_pp2() {
    let tmp = TmpGuard::new("tp2_pp2");
    let mdir = tmp.0.join("dsv41_mini");
    let dsdir = tmp.0.join("dspark_mini");
    let st1_out = tmp.0.join("stage1");
    fs::create_dir_all(&mdir).unwrap();
    fs::create_dir_all(&dsdir).unwrap();

    fs::write(
        mdir.join("config.json"),
        serde_json::to_vec(&json!({
            "architectures": ["DeepseekV41ForCausalLM"],
            "num_hidden_layers": 2,
            "n_routed_experts": 2
        }))
        .unwrap(),
    )
    .unwrap();
    let mut items = vec![
        (
            "embed.weight".into(),
            "BF16",
            vec![8, 32],
            bf16(&vec![1.0; 256]),
        ),
        ("norm.weight".into(), "BF16", vec![32], bf16(&[1.0; 32])),
        (
            "head.weight".into(),
            "BF16",
            vec![8, 32],
            bf16(&vec![0.5; 256]),
        ),
    ];
    push_layer(&mut items, "layers.0");
    push_layer(&mut items, "layers.1");
    write_st(&mdir.join("model.safetensors"), &items);

    fs::write(
        dsdir.join("config.json"),
        serde_json::to_vec(&json!({"num_hidden_layers": 1, "dspark_n_routed_experts": 2})).unwrap(),
    )
    .unwrap();
    let mut d_items = vec![
        (
            "mtp.0.main_proj.weight".into(),
            "F8_E4M3",
            vec![32, 64],
            vec![0x38; 32 * 64],
        ),
        (
            "mtp.0.main_proj.scale".into(),
            "F8_E8M0",
            vec![2, 4],
            vec![127u8; 8],
        ),
        (
            "mtp.0.main_norm.weight".into(),
            "BF16",
            vec![32],
            bf16(&[1.0; 32]),
        ),
        (
            "mtp.0.norm.weight".into(),
            "BF16",
            vec![32],
            bf16(&[1.0; 32]),
        ),
        (
            "mtp.0.markov_head.embed.weight".into(),
            "BF16",
            vec![8, 16],
            bf16(&vec![0.5; 128]),
        ),
        (
            "mtp.0.markov_head.head.weight".into(),
            "BF16",
            vec![8, 16],
            bf16(&vec![0.25; 128]),
        ),
        (
            "mtp.0.confidence_head.proj.weight".into(),
            "BF16",
            vec![1, 48],
            bf16(&[-0.375; 48]),
        ),
    ];
    push_layer(&mut d_items, "mtp.0");
    write_st(&dsdir.join("model.safetensors"), &d_items);

    let sum = pack_deepseek_v41_stage(
        &mdir,
        &st1_out,
        &Dsv41PackOptions {
            tp_size: 2,
            pp_size: 2,
            pp_stage: 1,
            layer_split: Some("1,1".into()),
            dspark_dir: Some(dsdir),
            dedup_replicated: true,
            shard_lm_head: true,
            checksum: true,
            skip_verify: false,
        },
    )
    .unwrap();
    assert!(sum.has_mtp);
    assert!(st1_out.join("stage_info.json").is_file());

    let f0 = OnecwFile::open(&st1_out.join("rank0.1cw")).unwrap();
    assert_eq!(f0.header().reserved, 1);
    assert!(!f0.has_tensor("embed_tokens.weight"));
    assert!(f0.has_tensor("norm.weight"));
    assert_eq!(f0.tensor("lm_head.weight").unwrap().shape, vec![4, 32]);
    assert_eq!(
        f0.tensor("layers.1.ffn.experts.w13.weight").unwrap().shape,
        vec![2, 64, 16]
    );
    assert_eq!(
        f0.tensor("layers.1.ffn.experts.w2.weight").unwrap().shape,
        vec![2, 32, 16]
    );
    let sc = f0
        .read_tensor_bytes("layers.1.ffn.shared_experts.gate_up_proj.weight_scale_inv")
        .unwrap()
        .unwrap();
    assert_eq!(f32::from_le_bytes(sc[..4].try_into().unwrap()), 2.0);

    let ds_f0 = OnecwFile::open(&tmp.0.join("dsv41_dspark/rank0.1cw")).unwrap();
    assert!(ds_f0.has_tensor("embed_tokens.weight"));
    assert_eq!(ds_f0.tensor("markov_head.weight").unwrap().dtype, "bf16");
    assert_eq!(
        ds_f0.tensor("markov_head.weight").unwrap().shape,
        vec![4, 16]
    );
    // Every rank knows the confidence head. Its numbers are in the file of rank 0, which hands them on.
    let head = [-0.375f32; 48].map(f32::to_le_bytes).concat();
    for (rank, numbers) in [(0, Some(&head[..])), (1, None)] {
        let pack = OnecwFile::open(&tmp.0.join(format!("dsv41_dspark/rank{rank}.1cw"))).unwrap();
        let meta = pack.tensor("confidence_head.weight").unwrap();
        assert_eq!((meta.dtype.as_str(), &meta.shape), ("fp32", &vec![1, 48]));
        let bytes = pack.read_tensor_bytes("confidence_head.weight").unwrap();
        assert_eq!(bytes.as_deref(), numbers);
    }
}

/// The experts of a layer in FITQ 2.0, two of width 256 for a hidden size of 128. Every matrix has a code of its own.
fn fitq2_experts(l: usize, codes: [(&str, usize); 4]) -> Vec<Tensor> {
    let signs = |name: String, n: usize| -> Tensor {
        let record = json!({"kind": "signs", "shape": [n], "block": 128});
        (name, record, vec![("bits", vec![0x5A; n / 8])])
    };
    let packed = |name: String,
                  [rows, cols]: [usize; 2],
                  sign_in: &str,
                  (code, tile): (&str, usize)|
     -> Tensor {
        let record = json!({"kind": "packed", "shape": [rows, cols], "code": code, "unit": 0.13, "rot_in": 128,
            "rot_out": 128, "sign_in": sign_in, "tile_order": "input_major"});
        let parts = vec![
            ("streams", vec![0x35; rows * cols / 256 * tile]),
            ("s_row", f32b(&vec![0.02; rows])),
            ("out_signs", vec![0x0F; rows / 8]),
        ];
        (name, record, parts)
    };
    let gate_up_in = format!("L{l}.in.ffn.experts.gate_up");
    let mut out = vec![signs(gate_up_in.clone(), 128)];
    for e in 0..2 {
        let (x, down_in) = (
            format!("layers.{l}.ffn.experts.{e}"),
            format!("L{l}.in.ffn.experts.{e}.down"),
        );
        out.push(signs(down_in.clone(), 256));
        out.push(packed(
            format!("{x}.gate_up"),
            [512, 128],
            &gate_up_in,
            codes[2 * e],
        ));
        out.push(packed(
            format!("{x}.down"),
            [128, 256],
            &down_in,
            codes[2 * e + 1],
        ));
    }
    out
}

/// A folder as FITQ 2.0 writes it for DeepSeek-V4.1, with the released tensors in `released/`.
fn fitq2_model(tag: &str, last_code: (&str, usize)) -> TmpGuard {
    let dir = TmpGuard::new(tag);
    let config = json!({"architectures": ["DeepseekV41ForCausalLM"], "num_hidden_layers": 2, "n_routed_experts": 2,
        "hidden_size": 128, "moe_intermediate_size": 256, "quantization_config": {"quant_method": "fitq"}});
    fs::write(dir.0.join("config.json"), config.to_string()).unwrap();
    let codes = [("fq2", 64), ("fq3", 96), ("fq2p5", 80), last_code];
    let shards = [fitq2_experts(0, codes), fitq2_experts(1, codes)];
    write_folder_as(&dir.0, &shards, ["layers.", "ffn.experts"]);
    let mut items = vec![
        (
            "embed.weight".into(),
            "BF16",
            vec![8, 128],
            bf16(&[1.5; 1024]),
        ),
        ("norm.weight".into(), "BF16", vec![32], bf16(&[1.0; 32])),
        ("head.weight".into(), "BF16", vec![8, 32], bf16(&[0.5; 256])),
    ];
    push_layer(&mut items, "layers.0");
    push_layer(&mut items, "layers.1");
    fs::create_dir(dir.0.join(RELEASED)).unwrap();
    write_st(&dir.0.join(RELEASED).join("model.safetensors"), &items);
    dir
}

fn pack_tp2(dir: &TmpGuard) -> Result<PackSummary> {
    let opts = Dsv41PackOptions {
        tp_size: 2,
        pp_size: 1,
        dedup_replicated: false,
        ..Dsv41PackOptions::default()
    };
    pack_deepseek_v41_stage(&dir.0, &dir.0.join("out"), &opts)
}

#[test]
fn fitq2_experts_come_from_the_folder_and_the_rest_from_released() {
    let dir = fitq2_model("fitq2", ("fq4", 128));
    pack_tp2(&dir).unwrap();
    for rank in ["rank0.1cw", "rank1.1cw"] {
        let file = OnecwFile::open(&dir.0.join("out").join(rank)).unwrap();
        for l in 0..2 {
            let meta = format!("layers.{l}.ffn.experts.fitq_meta");
            let meta = file.read_tensor_bytes(&meta).unwrap().unwrap();
            let meta: Vec<i32> = meta
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| i32::from_le_bytes(*w))
                .collect();
            // Width of a rank, a code per matrix, rotations of 128. Gate and up share their inputs' signs, and all
            // experts those of down's outputs: then one rotation per token does for all of them.
            assert_eq!(
                (&meta[..8], meta[14]),
                (&[128, 10, 10, 10, 128, 128, 128, 1][..], 1)
            );
            assert!(!file.has_tensor(&format!("layers.{l}.ffn.experts.w2.weight")));
            assert!(file.has_tensor(&format!("layers.{l}.attn.wq_b.weight")));
        }
        // Half of every matrix: 512 tiles of gate and as many of up in 2 and 2.5 bits, 128 tiles of down in 3 and 4.
        let bytes = |w: &str| {
            file.tensor(&format!("layers.0.ffn.experts.fitq_{w}.trellis"))
                .unwrap()
                .nbytes
        };
        assert_eq!(
            [bytes("w1"), bytes("w3"), bytes("w2")],
            [64 * (64 + 80), 64 * (64 + 80), 64 * (96 + 128)]
        );
    }
    // The word table is a file of its own for CPU RAM, and no card has a copy.
    let words = OnecwFile::open(&dir.0.join("out").join(WORD_TABLE_FILE)).unwrap();
    assert_eq!(words.tensor("embed_tokens.weight").unwrap().shape, [8, 128]);
    let rows = words
        .read_tensor_bytes("embed_tokens.weight")
        .unwrap()
        .unwrap();
    assert_eq!(rows, 0x3E00u16.to_le_bytes().repeat(8 * 128));
    let rank0 = OnecwFile::open(&dir.0.join("out/rank0.1cw")).unwrap();
    assert!(!rank0.has_tensor("embed_tokens.weight"));
    // For a comparison, a layer can keep its experts as released.
    fs::write(dir.0.join("mxfp4_layers.txt"), "1\n").unwrap();
    pack_tp2(&dir).unwrap();
    let file = OnecwFile::open(&dir.0.join("out/rank0.1cw")).unwrap();
    assert!(file.has_tensor("layers.0.ffn.experts.fitq_meta"));
    assert!(!file.has_tensor("layers.1.ffn.experts.fitq_meta"));
    assert!(file.has_tensor("layers.1.ffn.experts.w2.weight"));
    let info: Value =
        serde_json::from_slice(&fs::read(dir.0.join("out/stage_info.json")).unwrap()).unwrap();
    assert_eq!(info["mxfp4_layers"], json!([1]));
    assert_eq!(info["expert_weights_sha256"], json!("1".repeat(64)));
}

#[test]
fn a_fitq2_folder_that_the_engine_cannot_run_is_refused() {
    let error = |dir: &TmpGuard| format!("{:#}", pack_tp2(dir).unwrap_err());
    let unknown_code = error(&fitq2_model("fq4p5", ("fq4p5", 144)));
    assert!(
        unknown_code.contains("no kernel for the code 'fq4p5'"),
        "{unknown_code}"
    );
    let dir = fitq2_model("refused", ("fq4", 128));
    fs::write(dir.0.join("mxfp4_layers.txt"), "0, 2").unwrap();
    let no_layer = error(&dir);
    assert!(no_layer.contains("there is no layer '2'"), "{no_layer}");
    fs::remove_dir_all(dir.0.join(RELEASED)).unwrap();
    let no_rest = error(&dir);
    assert!(no_rest.contains("no released/"), "{no_rest}");
}

#[test]
fn layers_that_read_the_index_keys_of_another_layer_keep_their_own_index() {
    let tmp = TmpGuard::new("index");
    let file = tmp.0.join("model.safetensors");
    let mut items = Vec::new();
    push_layer(&mut items, "layers.0");
    let p = "layers.0.attn.indexer";
    items.push((
        format!("{p}.wq_b.weight"),
        "F8_E4M3",
        vec![64, 32],
        vec![0x38; 64 * 32],
    ));
    items.push((
        format!("{p}.wq_b.scale"),
        "F8_E8M0",
        vec![2, 1],
        vec![127u8; 2],
    ));
    items.push((
        format!("{p}.weights_proj.weight"),
        "BF16",
        vec![32, 32],
        bf16(&vec![0.5; 32 * 32]),
    ));
    write_st(&file, &items);
    let store = RawSafetensorsStore::open(&tmp.0).unwrap();
    let on_all_cards = |tp: usize| -> Vec<String> {
        let entries = prepare_v41_rep_layer(&store, 0, tp).unwrap();
        let names = entries.into_iter().map(|e| e.name);
        names.filter(|n| n.contains("indexer")).collect()
    };
    let whole = [
        "wq_b.weight",
        "wq_b.weight_scale_inv",
        "weights_proj.weight",
    ];
    assert_eq!(on_all_cards(3), whole.map(|n| format!("{p}.{n}")));
    // Two cards share the 32 heads, so nothing of the index is on both.
    assert!(on_all_cards(2).is_empty());
}
