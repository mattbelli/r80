// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests for Muse-Glimmer NVFP4 & BF16->FP16 + DFlash-2 `.1cw` packing.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use super::{
    MuseGlimmerPackOptions, muse_glimmer_padded_vocab, pack_muse_glimmer_to_onecw,
    parse_muse_glimmer_meta,
};
use crate::onecw_writer::OnecwFile;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(std::path::PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("1cat_muse_pack_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut header: BTreeMap<String, Value> = BTreeMap::new();
    let mut offset = 0usize;
    let mut blob = Vec::new();
    for (name, dtype, shape, data) in tensors {
        let end = offset + data.len();
        header.insert(
            (*name).to_string(),
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [offset, end] }),
        );
        blob.extend_from_slice(data);
        offset = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&header).unwrap();
    while !hdr_bytes.len().is_multiple_of(8) {
        hdr_bytes.push(b' ');
    }
    let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + blob.len());
    file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&hdr_bytes);
    file_bytes.extend_from_slice(&blob);
    fs::write(path, file_bytes).unwrap();
}

fn push_nvfp4(
    out: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    prefix: &str,
    n: usize,
    k: usize,
    scale2: f32,
    shape_1d: bool,
    with_input_scale: bool,
) {
    out.push((
        format!("{prefix}.weight"),
        "U8",
        vec![n, k / 2],
        vec![0x21u8; n * (k / 2)],
    ));
    out.push((
        format!("{prefix}.weight_scale"),
        "F8_E4M3",
        vec![n, k / 16],
        vec![0x38u8; n * (k / 16)],
    ));
    out.push((
        format!("{prefix}.weight_scale_2"),
        "F32",
        if shape_1d { vec![1] } else { vec![] },
        scale2.to_le_bytes().to_vec(),
    ));
    if with_input_scale {
        out.push((
            format!("{prefix}.input_scale"),
            "F32",
            vec![],
            1.0f32.to_le_bytes().to_vec(),
        ));
    }
}

fn write_synthetic_model(dir: &Path, nvfp4: bool) {
    let (v, h, inter, hq, hkv, d, nl) = (200usize, 128usize, 256usize, 4usize, 2usize, 32usize, 2);
    let mut cfg = json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": v,
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": nl,
            "num_attention_heads": hq,
            "num_key_value_heads": hkv,
            "head_dim": d,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "sliding_window": 2048,
            "rope_parameters": { "rope_theta": 500000.0 },
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 0],
            "tie_word_embeddings": false
        }
    });
    if nvfp4 {
        cfg["quantization_config"] = json!({
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.language_model.layers.0.mlp.gate_proj": {"quant_algo": "NVFP4", "group_size": 16}
            }
        });
    }
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

    let mut ts: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let bf16_one = |cnt: usize| [0x80u8, 0x3Fu8].repeat(cnt);
    if nvfp4 {
        push_nvfp4(
            &mut ts,
            "model.language_model.embed_tokens",
            v,
            h,
            0.25,
            true,
            false,
        );
        push_nvfp4(&mut ts, "lm_head", v, h, 0.5, false, false);
    } else {
        ts.push((
            "model.language_model.embed_tokens.weight".into(),
            "BF16",
            vec![v, h],
            bf16_one(v * h),
        ));
        ts.push(("lm_head.weight".into(), "BF16", vec![v, h], bf16_one(v * h)));
    }
    ts.push((
        "model.language_model.norm.weight".into(),
        "BF16",
        vec![h],
        bf16_one(h),
    ));
    // Dummy vision tensor must be skipped cleanly.
    ts.push((
        "model.vision_tower.patch.weight".into(),
        "BF16",
        vec![4, 4],
        bf16_one(16),
    ));

    for i in 0..nl {
        let lp = format!("model.language_model.layers.{i}");
        for ln in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            ts.push((format!("{lp}.{ln}.weight"), "BF16", vec![h], bf16_one(h)));
        }
        let projs = [
            ("self_attn.q_proj", hq * d, h, false),
            ("self_attn.gate_proj", hq * d, h, false),
            ("self_attn.k_proj", hkv * d, h, false),
            ("self_attn.v_proj", hkv * d, h, false),
            ("self_attn.o_proj", h, hq * d, false),
            ("mlp.gate_proj", inter, h, true),
            ("mlp.up_proj", inter, h, true),
            ("mlp.down_proj", h, inter, true),
        ];
        for (idx, (name, n, k, in_sc)) in projs.into_iter().enumerate() {
            let key = format!("{lp}.{name}");
            if nvfp4 {
                push_nvfp4(
                    &mut ts,
                    &key,
                    n,
                    k,
                    0.125 + (idx as f32) * 0.01,
                    false,
                    in_sc,
                );
            } else {
                ts.push((format!("{key}.weight"), "BF16", vec![n, k], bf16_one(n * k)));
            }
        }
    }
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = ts
        .into_iter()
        .map(|(n, dt, sh, b)| (Box::leak(n.into_boxed_str()) as &str, dt, sh, b))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &refs);
}

fn write_synthetic_dflash2(dir: &Path, nvfp4: bool) {
    let (v, h, inter, hq, hkv, d, rank_dim) = (
        200usize, 128usize, 256usize, 4usize, 4usize, 32usize, 16usize,
    );
    let cfg = json!({
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": hq,
        "num_key_value_heads": hkv,
        "head_dim": d,
        "vocab_size": v,
        "is_causal": false,
        "sliding_window": 2048,
        "rope_parameters": { "rope_theta": 500000.0 },
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 199,
            "target_layer_ids": [0, 1],
            "conv_kernel_size": 2,
            "conv_group_size": 16
        }
    });
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let bf16_one = |cnt: usize| [0x80u8, 0x3Fu8].repeat(cnt);
    let mut ts: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    if nvfp4 {
        push_nvfp4(&mut ts, "fc", h, 2 * h, 0.3, false, false);
    } else {
        ts.push((
            "fc.weight".into(),
            "BF16",
            vec![h, 2 * h],
            bf16_one(h * 2 * h),
        ));
    }
    ts.push(("hidden_norm.weight".into(), "BF16", vec![h], bf16_one(h)));
    ts.push(("norm.weight".into(), "BF16", vec![h], bf16_one(h)));
    ts.push((
        "layers.0.input_layernorm.weight".into(),
        "BF16",
        vec![h],
        bf16_one(h),
    ));
    ts.push((
        "layers.0.post_attention_layernorm.weight".into(),
        "BF16",
        vec![h],
        bf16_one(h),
    ));
    ts.push((
        "layers.0.self_attn.q_norm.weight".into(),
        "BF16",
        vec![d],
        bf16_one(d),
    ));
    ts.push((
        "layers.0.self_attn.k_norm.weight".into(),
        "BF16",
        vec![d],
        bf16_one(d),
    ));
    ts.push((
        "layers.0.attention_conv.base_kernel".into(),
        "BF16",
        vec![2, 2, h],
        bf16_one(4 * h),
    ));
    ts.push((
        "layers.0.attention_conv.kernel_projection.weight".into(),
        "BF16",
        vec![32, h],
        bf16_one(32 * h),
    ));
    ts.push((
        "layers.0.mlp_conv.base_kernel".into(),
        "BF16",
        vec![2, 2, h],
        bf16_one(4 * h),
    ));
    ts.push((
        "layers.0.mlp_conv.kernel_projection.weight".into(),
        "BF16",
        vec![32, h],
        bf16_one(32 * h),
    ));
    for (name, n, k) in [
        ("self_attn.q_proj", hq * d, h),
        ("self_attn.k_proj", hkv * d, h),
        ("self_attn.v_proj", hkv * d, h),
        ("self_attn.o_proj", h, hq * d),
        ("mlp.gate_proj", inter, h),
        ("mlp.up_proj", inter, h),
        ("mlp.down_proj", h, inter),
    ] {
        let key = format!("layers.0.{name}");
        if nvfp4 {
            push_nvfp4(&mut ts, &key, n, k, 0.25, false, false);
        } else {
            ts.push((format!("{key}.weight"), "BF16", vec![n, k], bf16_one(n * k)));
        }
    }
    ts.push((
        "candidate_selector.hidden_projection.weight".into(),
        "BF16",
        vec![rank_dim, h],
        bf16_one(rank_dim * h),
    ));
    ts.push((
        "candidate_selector.predecessor_codebook".into(),
        "BF16",
        vec![v, rank_dim],
        bf16_one(v * rank_dim),
    ));
    ts.push((
        "candidate_selector.successor_codebook".into(),
        "BF16",
        vec![v, rank_dim],
        bf16_one(v * rank_dim),
    ));
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = ts
        .into_iter()
        .map(|(n, dt, sh, b)| (Box::leak(n.into_boxed_str()) as &str, dt, sh, b))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &refs);
}

#[test]
fn packs_nvfp4_and_dflash2_across_tp1_tp2_tp4_with_vocab_padding() {
    assert_eq!(muse_glimmer_padded_vocab(202_048), 202_240);
    let model = TempDir::new("nvfp4_m");
    let df = TempDir::new("nvfp4_df");
    write_synthetic_model(&model.0, true);
    write_synthetic_dflash2(&df.0, true);

    for tp in [1usize, 2, 4] {
        let out = TempDir::new(&format!("nvfp4_out_tp{tp}"));
        let sum = pack_muse_glimmer_to_onecw(
            &model.0,
            &out.0,
            &MuseGlimmerPackOptions {
                tp_size: tp,
                dflash2_dir: Some(df.0.clone()),
                prepack_qpn2: true,
                dedup_replicated: true,
            },
        )
        .unwrap();
        assert!(sum.has_dflash2 && !sum.has_mtp);
        let f0 = OnecwFile::open(&out.0.join("rank0.1cw")).unwrap();
        let meta_bytes = f0
            .read_tensor_bytes("muse_glimmer.meta_json")
            .unwrap()
            .unwrap();
        let meta = parse_muse_glimmer_meta(&meta_bytes).unwrap();
        assert_eq!((meta.unpadded_vocab_size, meta.vocab_size), (200, 256));
        assert_eq!(meta.layer_is_sliding, vec![true, false]);
        assert_eq!(meta.layer_use_rope, vec![true, false]);
        assert_eq!(
            f0.tensor("embed_tokens.weight").unwrap().shape,
            vec![256, 128]
        );
        assert_eq!(
            f0.tensor("lm_head.weight_packed").unwrap().shape,
            vec![(256 / tp) as i64, 64]
        );
        assert_eq!(
            f0.tensor("dflash2.fc.weight_packed").unwrap().layout,
            "nvfp4_qpn2"
        );
        assert!(f0.tensor("dflash2.fc.weight_packed").unwrap().replicated);
        assert_eq!(
            f0.tensor("dflash2.candidate_selector.predecessor_codebook")
                .unwrap()
                .shape,
            vec![(256 / tp) as i64, 16]
        );
        // Fused `[q, gate, k, v]` + KV replication (TP=4 with 2 KV heads -> 1 local KV head = 32).
        let exp_q_rows = (4 / tp) * 32;
        let exp_kv_rows = (2 / tp).max(1) * 32;
        assert_eq!(
            f0.tensor("layers.0.self_attn.qkvg_proj.weight_packed")
                .unwrap()
                .shape,
            vec![(2 * exp_q_rows + 2 * exp_kv_rows) as i64, 64]
        );
        assert_eq!(
            f0.tensor("layers.0.mlp.gate_up_proj.weight_packed")
                .unwrap()
                .shape,
            vec![(2 * 256 / tp) as i64, 64]
        );
        if tp > 1 {
            let f1 = OnecwFile::open(&out.0.join("rank1.1cw")).unwrap();
            assert!(
                f1.read_tensor_bytes("dflash2.fc.weight_packed")
                    .unwrap()
                    .is_none()
            );
        }
    }
}

#[test]
fn packs_bf16_to_fp16_and_bf16_dflash2_tp2() {
    let model = TempDir::new("bf16_m");
    let df = TempDir::new("bf16_df");
    write_synthetic_model(&model.0, false);
    write_synthetic_dflash2(&df.0, false);
    let out = TempDir::new("bf16_out_tp2");
    let sum = pack_muse_glimmer_to_onecw(
        &model.0,
        &out.0,
        &MuseGlimmerPackOptions {
            tp_size: 2,
            dflash2_dir: Some(df.0.clone()),
            prepack_qpn2: false,
            dedup_replicated: true,
        },
    )
    .unwrap();
    assert!(sum.has_dflash2);
    let f0 = OnecwFile::open(&out.0.join("rank0.1cw")).unwrap();
    assert_eq!(f0.tensor("lm_head.weight").unwrap().dtype, "fp16");
    assert_eq!(f0.tensor("lm_head.weight").unwrap().shape, vec![128, 128]);
    assert_eq!(f0.tensor("dflash2.fc.weight").unwrap().dtype, "fp16");
    assert_eq!(
        f0.tensor("dflash2.layers.0.mlp.gate_up_proj.weight")
            .unwrap()
            .shape,
        vec![256, 128]
    );
}

#[test]
fn packs_mxfp8_nvfp4_vision_tower_with_permutations_and_tp2_dedup() {
    use crate::gguf_dequant::{f16_to_f32, f32_to_f16};
    use crate::pack_ops::{dequant_mxfp8_to_fp16, e8m0_to_f32};

    // 1. Unit-verify E8M0 + MXFP8 dequantization exactness.
    assert!((e8m0_to_f32(127) - 1.0).abs() < 1e-7);
    assert!((e8m0_to_f32(126) - 0.5).abs() < 1e-7);
    assert!((e8m0_to_f32(128) - 2.0).abs() < 1e-7);
    // FP8 E4M3FN 0x38 = 1.0, 0x40 = 2.0; scale 126 = 0.5 -> [0.5, 1.0, ...]
    let mut codes = vec![0x38u8; 32];
    codes[1] = 0x40;
    let fp16_dq = dequant_mxfp8_to_fp16(&codes, &[126u8], 1, 32).unwrap();
    let v0 = f16_to_f32(u16::from_le_bytes([fp16_dq[0], fp16_dq[1]]));
    let v1 = f16_to_f32(u16::from_le_bytes([fp16_dq[2], fp16_dq[3]]));
    assert!((v0 - 0.5).abs() < 1e-4 && (v1 - 1.0).abs() < 1e-4);

    // 2. Unit-verify `[O, T=2, C=3, P^2] -> [O, C=3, T=2, P^2]` patch_embedding permutation.
    let (vh, t, p2) = (2usize, 2usize, 4usize);
    let mut src_pe = Vec::with_capacity(vh * t * 3 * p2 * 2);
    for r in 0..vh {
        for ti in 0..t {
            for c in 0..3 {
                for pix in 0..p2 {
                    let val = (r * 100 + ti * 30 + c * 10 + pix) as f32;
                    src_pe.extend_from_slice(&f32_to_f16(val).to_le_bytes());
                }
            }
        }
    }
    let dst_pe = super::vision::permute_patch_embed_tc_to_ct_fp16(&src_pe, vh, t, p2).unwrap();
    for r in 0..vh {
        for c in 0..3 {
            for ti in 0..t {
                for pix in 0..p2 {
                    let idx = (r * 3 * t * p2 + c * t * p2 + ti * p2 + pix) * 2;
                    let got = f16_to_f32(u16::from_le_bytes([dst_pe[idx], dst_pe[idx + 1]]));
                    let exp = (r * 100 + ti * 30 + c * 10 + pix) as f32;
                    assert!((got - exp).abs() < 1e-3);
                }
            }
        }
    }

    // 3. Unit-verify `[out, c, sub] -> [out, sub, c]` adapter.fc1 column permutation.
    let mut src_ad = Vec::new();
    for r in 0..2usize {
        for c in 0..3usize {
            for sub in 0..4usize {
                let val = (r * 100 + c * 10 + sub) as f32;
                src_ad.extend_from_slice(&f32_to_f16(val).to_le_bytes());
            }
        }
    }
    let dst_ad = super::vision::permute_adapter_cols_fp16(&src_ad, 2, 12, 3).unwrap();
    for r in 0..2usize {
        for sub in 0..4usize {
            for c in 0..3usize {
                let idx = (r * 12 + sub * 3 + c) * 2;
                let got = f16_to_f32(u16::from_le_bytes([dst_ad[idx], dst_ad[idx + 1]]));
                let exp = (r * 100 + c * 10 + sub) as f32;
                assert!((got - exp).abs() < 1e-3);
            }
        }
    }

    // 4. End-to-end synthetic Muse-Glimmer vision pack (MXFP8 attn/fc2 + NVFP4 fc1 + BF16 adapter).
    let model = TempDir::new("vis_m");
    write_synthetic_model(&model.0, true);
    let mut cfg: Value =
        serde_json::from_slice(&fs::read(model.0.join("config.json")).unwrap()).unwrap();
    cfg["vision_config"] = json!({
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "patch_size": 2,
        "temporal_patch_size": 2,
        "adapter_merge_size": 2,
        "window_size": 4,
        "layer_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "use_ij_pos_encoding": true,
        "layer_types": ["window_attention", "full_attention"]
    });
    fs::write(
        model.0.join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();
    fs::write(
        model.0.join("processor_config.json"),
        serde_json::to_vec(&json!({"image_processor": {"max_image_tokens": 2048}})).unwrap(),
    )
    .unwrap();

    let bf16_one = |cnt: usize| [0x80u8, 0x3Fu8].repeat(cnt);
    let mut vts: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.vision_tower.patch_embedder.patch_embedding.weight".into(),
            "BF16",
            vec![64, 24], // 3 * 2 * 2 * 2
            bf16_one(64 * 24),
        ),
        (
            "model.vision_tower.patch_embedder.position_embedding_table.weight".into(),
            "BF16",
            vec![16, 64], // 4x4 grid
            bf16_one(16 * 64),
        ),
        (
            "model.vision_tower.ln_pre.weight".into(),
            "BF16",
            vec![64],
            bf16_one(64),
        ),
        (
            "model.vision_tower.ln_pre.bias".into(),
            "BF16",
            vec![64],
            bf16_one(64),
        ),
        (
            "model.vision_tower.ln_post.weight".into(),
            "BF16",
            vec![64],
            bf16_one(64),
        ),
        (
            "model.vision_tower.ln_post.bias".into(),
            "BF16",
            vec![64],
            bf16_one(64),
        ),
        (
            "model.vision_adapter.fc1.weight".into(),
            "BF16",
            vec![96, 256],
            bf16_one(96 * 256),
        ),
        (
            "model.vision_adapter.fc2.weight".into(),
            "BF16",
            vec![96, 96],
            bf16_one(96 * 96),
        ),
        (
            "model.vision_projection.weight".into(),
            "BF16",
            vec![128, 96],
            bf16_one(128 * 96),
        ),
    ];
    for l in 0..2usize {
        let lp = format!("model.vision_tower.layers.{l}");
        for nm in ["norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"] {
            vts.push((format!("{lp}.{nm}"), "BF16", vec![64], bf16_one(64)));
        }
        for ap in ["attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj"] {
            vts.push((
                format!("{lp}.{ap}.weight"),
                "F8_E4M3",
                vec![64, 64],
                vec![0x38u8; 64 * 64],
            ));
            vts.push((
                format!("{lp}.{ap}.weight_scale_inv"),
                "U8",
                vec![64, 2],
                vec![127u8; 64 * 2],
            ));
            vts.push((format!("{lp}.{ap}.bias"), "BF16", vec![64], bf16_one(64)));
        }
        push_nvfp4(
            &mut vts,
            &format!("{lp}.mlp.fc1"),
            128,
            64,
            0.25,
            true,
            false,
        );
        vts.push((
            format!("{lp}.mlp.fc1.bias"),
            "BF16",
            vec![128],
            bf16_one(128),
        ));
        vts.push((
            format!("{lp}.mlp.fc2.weight"),
            "F8_E4M3",
            vec![64, 128],
            vec![0x38u8; 64 * 128],
        ));
        vts.push((
            format!("{lp}.mlp.fc2.weight_scale_inv"),
            "U8",
            vec![64, 4],
            vec![127u8; 64 * 4],
        ));
        vts.push((format!("{lp}.mlp.fc2.bias"), "BF16", vec![64], bf16_one(64)));
    }
    let vrefs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vts
        .into_iter()
        .map(|(n, dt, sh, b)| (Box::leak(n.into_boxed_str()) as &str, dt, sh, b))
        .collect();
    write_safetensors(&model.0.join("model-vision.safetensors"), &vrefs);

    let out = TempDir::new("vis_out_tp2");
    pack_muse_glimmer_to_onecw(
        &model.0,
        &out.0,
        &MuseGlimmerPackOptions {
            tp_size: 2,
            dflash2_dir: None,
            prepack_qpn2: true,
            dedup_replicated: true,
        },
    )
    .unwrap();
    assert!(out.0.join("processor_config.json").is_file());
    let f0 = OnecwFile::open(&out.0.join("rank0.1cw")).unwrap();
    let f1 = OnecwFile::open(&out.0.join("rank1.1cw")).unwrap();
    let meta = parse_muse_glimmer_meta(
        &f0.read_tensor_bytes("muse_glimmer.meta_json")
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    let vm = meta.vision.expect("vision metadata present");
    assert_eq!(
        (vm.hidden_size, vm.num_hidden_layers, vm.head_dim),
        (64, 2, 32)
    );
    assert_eq!(vm.layer_is_full_attention, vec![false, true]);
    assert!(vm.use_ij_pos_encoding);
    assert_eq!(vm.max_image_tokens, 2048);
    assert_eq!(
        f0.tensor("vision.layers.0.attn.qkv.weight").unwrap().shape,
        vec![192, 64]
    );
    assert_eq!(
        f0.tensor("vision.layers.0.mlp.fc1.weight").unwrap().shape,
        vec![128, 64]
    );
    assert_eq!(
        f0.tensor("vision.adapter.fc1.weight").unwrap().shape,
        vec![96, 256]
    );
    assert_eq!(
        f0.tensor("vision.projection.weight").unwrap().shape,
        vec![128, 96]
    );
    // Replicated dedup across TP=2: rank1 omits payload bytes.
    assert!(
        f1.read_tensor_bytes("vision.layers.0.attn.qkv.weight")
            .unwrap()
            .is_none()
    );
}
