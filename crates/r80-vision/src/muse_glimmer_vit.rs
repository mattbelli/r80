// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Pure-CUDA Muse-Glimmer 1.5 Vision Tower + Pixel-Shuffle Adapter + Projection.
//
// Exact BF16-range-preserving execution matching `MuseGlimmerForConditionalGeneration`:
//   - Replicated FP16 ViT weights (dequantized from MXFP8 + NVFP4 at pack time)
//   - True FP32 residual stream (`d_hidden_f32`) across all 50 ViT layers via
//     `onecat_gemm_fp16(out_fp32=true, beta=1.0)` + `onecat_vision_layernorm_fp32`
//     (layer 49 reaches ~196k pre-`ln_post`, cleanly handled with zero FP16 overflow!)
//   - Sparse 32x32 window attention (`cu_window`) + full global attention (`cu_global`)
//     via `onecat_vision_varlen_sdpa_fp16` (fast path D=96, zero mask materialization)
//   - 1-indexed 2D RoPE (NeoX half-split), exact erf GELU (`onecat_vision_gelu_erf_fp16`),
//     `inv_perm` un-permute via `onecat_qpn_gather_rows_fp16`, 2x2 `spatial_merge_fp16`,
//     column-permuted `vision_adapter.fc1 -> gelu_erf -> fc2 -> gelu_erf -> vision_projection`
//   - Emits RAW FP16 embeddings `[total_merged, 6656]` BEFORE `perception_emb_norm` so splicing
//     into `MuseGlimmerRank::d_residual` before `embed_norm` applies weightless RMSNorm ONCE.
// Strictly zero `unsafe`, zero `.unwrap()/.expect()`.

use std::ptr;

use anyhow::{Result, bail};
use r80_ops::linear as ops_linear;
use r80_ops::mem as ops_mem;
use r80_ops::tensor as ops_tensor;
use r80_ops::vision as ops_vision;
use r80_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmFp16Desc, OnecatSplit4WayDesc, OnecatStream,
    OnecatVisionLayerNormDesc, OnecatVisionPatchifyDesc, OnecatVisionRope2dDesc,
    OnecatVisionSdpaDesc, OnecatVisionSpatialMergeDesc, Session,
};
use r80_weights::{MuseGlimmerVisionPackMeta, WeightArena, f16_to_f32};
use tracing::info;

use crate::muse_glimmer_preprocess::MuseGlimmerHostBatch;
pub use crate::muse_glimmer_preprocess::{
    MUSE_GLIMMER_DEFAULT_MAX_IMAGE_TOKENS, MUSE_GLIMMER_DEFAULT_MERGE_SIZE,
    MUSE_GLIMMER_DEFAULT_NORM_EPS, MUSE_GLIMMER_DEFAULT_PATCH_SIZE,
    MUSE_GLIMMER_DEFAULT_ROPE_THETA, MUSE_GLIMMER_DEFAULT_TEMPORAL_PATCH_SIZE,
    MUSE_GLIMMER_DEFAULT_WINDOW_SIZE, MUSE_GLIMMER_IMAGE_END_TOKEN_ID,
    MUSE_GLIMMER_IMAGE_START_TOKEN_ID, MUSE_GLIMMER_IMAGE_TOKEN_ID, MUSE_GLIMMER_MEAN,
    MUSE_GLIMMER_STD, MuseGlimmerGrid, MuseGlimmerWindowPerm, append_muse_glimmer_rope_2d,
    build_muse_glimmer_window_perm, interpolate_muse_glimmer_pos_embed_f32,
    pack_muse_glimmer_patches_permuted, plan_muse_glimmer_grid, resize_rgb_lanczos,
};
use crate::preprocess::RgbImage;
use crate::tower_types::{VisionLayerNormWeights, VisionLinear};

/// Returns `true` when `arena` contains packed Muse-Glimmer vision weights.
#[inline]
pub fn has_muse_glimmer_vision_weights(arena: &WeightArena) -> bool {
    arena.has("vision.patch_embedding.weight")
}

struct MuseGlimmerVitBlock {
    norm1: VisionLayerNormWeights,
    qkv: VisionLinear,
    proj: VisionLinear,
    norm2: VisionLayerNormWeights,
    fc1: VisionLinear,
    fc2: VisionLinear,
    is_full_attention: bool,
}

/// Reusable GPU scratch workspace for `MuseGlimmerVisionTower` (grows lazily, bounded by sub-batch).
#[derive(Default)]
pub struct MuseGlimmerVisionWorkspace {
    cap_patches: usize,
    cap_merged: usize,
    cap_images: usize,
    cap_windows: usize,
    d_raw_rgb: Option<DeviceBuffer>,
    d_patch_fp16: Option<DeviceBuffer>,
    d_patch_emb_f32: Option<DeviceBuffer>,
    d_pos_emb_f32: Option<DeviceBuffer>,
    d_hidden_f32: Option<DeviceBuffer>,
    d_normed_fp16: Option<DeviceBuffer>,
    d_unperm_fp16: Option<DeviceBuffer>,
    d_qkv: Option<DeviceBuffer>,
    d_q: Option<DeviceBuffer>,
    d_k: Option<DeviceBuffer>,
    d_v: Option<DeviceBuffer>,
    d_attn_out: Option<DeviceBuffer>,
    d_mlp: Option<DeviceBuffer>,
    d_rope_cos: Option<DeviceBuffer>,
    d_rope_sin: Option<DeviceBuffer>,
    d_inv_perm: Option<DeviceBuffer>,
    d_cu_global: Option<DeviceBuffer>,
    d_cu_window: Option<DeviceBuffer>,
    d_grid_hw: Option<DeviceBuffer>,
    d_merged: Option<DeviceBuffer>,
    d_adapter_mid: Option<DeviceBuffer>,
    d_adapter_out: Option<DeviceBuffer>,
    d_proj_out: Option<DeviceBuffer>,
}

impl MuseGlimmerVisionWorkspace {
    pub fn ensure_capacity(
        &mut self,
        sess: &Session,
        tower: &MuseGlimmerVisionTower,
        num_patches: usize,
        num_merged: usize,
        num_images: usize,
        num_windows: usize,
    ) -> Result<()> {
        let p = num_patches.max(1);
        let m = num_merged.max(1);
        let imgs = num_images.max(1);
        let wins = num_windows.max(1);
        let h = tower.hidden_size;
        let inter = tower.intermediate_size;
        let patch_dim = 3 * tower.temporal_patch_size * tower.patch_size * tower.patch_size;
        let half_hd = tower.head_dim / 2;
        let m2 = tower.merge_size * tower.merge_size;
        let ad_h = tower.adapter_hidden_size;
        let text_h = tower.text_hidden_size;

        if p > self.cap_patches {
            self.d_raw_rgb = Some(sess.alloc_buffer(p * patch_dim)?);
            self.d_patch_fp16 = Some(sess.alloc_buffer(p * patch_dim * 2)?);
            self.d_patch_emb_f32 = Some(sess.alloc_buffer(p * h * 4)?);
            self.d_pos_emb_f32 = Some(sess.alloc_buffer(p * h * 4)?);
            self.d_hidden_f32 = Some(sess.alloc_buffer(p * h * 4)?);
            self.d_normed_fp16 = Some(sess.alloc_buffer(p * h * 2)?);
            self.d_unperm_fp16 = Some(sess.alloc_buffer(p * h * 2)?);
            self.d_qkv = Some(sess.alloc_buffer(p * 3 * h * 2)?);
            self.d_q = Some(sess.alloc_buffer(p * h * 2)?);
            self.d_k = Some(sess.alloc_buffer(p * h * 2)?);
            self.d_v = Some(sess.alloc_buffer(p * h * 2)?);
            self.d_attn_out = Some(sess.alloc_buffer(p * h * 2)?);
            self.d_mlp = Some(sess.alloc_buffer(p * inter * 2)?);
            self.d_rope_cos = Some(sess.alloc_buffer(p * half_hd * 4)?);
            self.d_rope_sin = Some(sess.alloc_buffer(p * half_hd * 4)?);
            self.d_inv_perm = Some(sess.alloc_buffer(p * 4)?);
            self.cap_patches = p;
        }
        if m > self.cap_merged {
            self.d_merged = Some(sess.alloc_buffer(m * m2 * h * 2)?);
            self.d_adapter_mid = Some(sess.alloc_buffer(m * ad_h * 2)?);
            self.d_adapter_out = Some(sess.alloc_buffer(m * ad_h * 2)?);
            self.d_proj_out = Some(sess.alloc_buffer(m * text_h * 2)?);
            self.cap_merged = m;
        }
        if imgs > self.cap_images {
            self.d_cu_global = Some(sess.alloc_buffer((imgs + 1) * 4)?);
            self.d_grid_hw = Some(sess.alloc_buffer(imgs * 2 * 4)?);
            self.cap_images = imgs;
        }
        if wins > self.cap_windows {
            self.d_cu_window = Some(sess.alloc_buffer((wins + 1) * 4)?);
            self.cap_windows = wins;
        }
        Ok(())
    }

    #[inline]
    pub fn proj_out_ptr(&self) -> Result<DevicePtr> {
        self.d_proj_out
            .as_ref()
            .map(DevicePtr::from_buf)
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmerVisionWorkspace d_proj_out uninitialized"))
    }
}

/// Pure-CUDA Muse-Glimmer 1.5 Vision Tower + 2x2 Pixel-Shuffle Adapter + Projection.
pub struct MuseGlimmerVisionTower {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub window_size: usize,
    pub pos_embed_grid_size: usize,
    pub adapter_hidden_size: usize,
    pub text_hidden_size: usize,
    pub norm_eps: f32,
    pub rope_theta: f64,
    pub use_ij_pos_encoding: bool,
    pub max_image_tokens: usize,
    pos_table_f32: Vec<f32>,
    patch_embedding: VisionLinear,
    ln_pre: VisionLayerNormWeights,
    blocks: Vec<MuseGlimmerVitBlock>,
    ln_post: VisionLayerNormWeights,
    adapter_fc1: VisionLinear,
    adapter_fc2: VisionLinear,
    projection: VisionLinear,
}

fn req_linear(arena: &WeightArena, prefix: &str) -> Result<VisionLinear> {
    let (meta, ptr) = arena.get(&format!("{prefix}.weight"))?;
    if meta.shape.len() != 2 {
        bail!(
            "Muse-Glimmer vision '{prefix}.weight' expected 2D, got {:?}",
            meta.shape
        );
    }
    let bias = arena
        .get_opt(&format!("{prefix}.bias"))
        .map(|(_, p)| DevicePtr::from_raw(p));
    Ok(VisionLinear {
        weight: DevicePtr::from_raw(ptr),
        bias,
        out_features: meta.shape[0] as i32,
        in_features: meta.shape[1] as i32,
    })
}

fn req_ln(arena: &WeightArena, prefix: &str) -> Result<VisionLayerNormWeights> {
    let (_, gamma) = arena.get(&format!("{prefix}.weight"))?;
    let beta = arena
        .get_opt(&format!("{prefix}.bias"))
        .map(|(_, p)| DevicePtr::from_raw(p));
    Ok(VisionLayerNormWeights {
        gamma: DevicePtr::from_raw(gamma),
        beta,
    })
}

fn req_buf<'a>(slot: &'a Option<DeviceBuffer>, name: &str) -> Result<&'a DeviceBuffer> {
    slot.as_ref()
        .ok_or_else(|| anyhow::anyhow!("MuseGlimmerVisionWorkspace {name} missing"))
}

impl MuseGlimmerVisionTower {
    /// Auto-loads Muse-Glimmer vision weights from `arena` when present; returns `Ok(None)` for
    /// text-only packs.
    pub fn from_arena(
        arena: &WeightArena,
        meta: Option<&MuseGlimmerVisionPackMeta>,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        if !has_muse_glimmer_vision_weights(arena) {
            return Ok(None);
        }
        let patch_embedding = req_linear(arena, "vision.patch_embedding")?;
        let hidden_size = patch_embedding.out_features as usize;
        let ln_pre = req_ln(arena, "vision.ln_pre")?;
        let ln_post = req_ln(arena, "vision.ln_post")?;
        let adapter_fc1 = req_linear(arena, "vision.adapter.fc1")?;
        let adapter_fc2 = req_linear(arena, "vision.adapter.fc2")?;
        let projection = req_linear(arena, "vision.projection")?;

        let (pos_meta, pos_ptr) = arena.get("vision.position_embedding_table.weight")?;
        if pos_meta.shape.len() != 2 || pos_meta.shape[1] as usize != hidden_size {
            bail!(
                "Muse-Glimmer position_embedding_table shape {:?} incompatible with hidden={hidden_size}",
                pos_meta.shape
            );
        }
        let pos_rows = pos_meta.shape[0] as usize;
        let pos_grid_side = (pos_rows as f64).sqrt().round() as usize;
        if pos_grid_side * pos_grid_side != pos_rows {
            bail!("Muse-Glimmer position_embedding_table rows {pos_rows} is not a square");
        }
        let pos_raw_u16 = ops_mem::read_device_vec::<u16>(
            DevicePtr::from_raw(pos_ptr),
            pos_rows * hidden_size,
            stream,
        )?;
        let pos_table_f32: Vec<f32> = pos_raw_u16.into_iter().map(f16_to_f32).collect();

        let num_layers = (0usize..)
            .take_while(|l| arena.has(&format!("vision.layers.{l}.attn.qkv.weight")))
            .count();
        if num_layers == 0 {
            bail!("Muse-Glimmer vision pack has patch_embedding but zero transformer layers");
        }

        let patch_size = meta.map_or(MUSE_GLIMMER_DEFAULT_PATCH_SIZE, |m| m.patch_size);
        let temporal_patch_size = meta.map_or(MUSE_GLIMMER_DEFAULT_TEMPORAL_PATCH_SIZE, |m| {
            m.temporal_patch_size
        });
        let merge_size = meta.map_or(MUSE_GLIMMER_DEFAULT_MERGE_SIZE, |m| m.merge_size);
        let window_size = meta.map_or(MUSE_GLIMMER_DEFAULT_WINDOW_SIZE, |m| m.window_size);
        let num_heads = meta.map_or(16, |m| m.num_attention_heads);
        if num_heads == 0 || !hidden_size.is_multiple_of(num_heads) {
            bail!("Muse-Glimmer vision hidden={hidden_size} not divisible by heads={num_heads}");
        }
        let head_dim = hidden_size / num_heads;
        let norm_eps = meta.map_or(MUSE_GLIMMER_DEFAULT_NORM_EPS, |m| m.layer_norm_eps);
        let rope_theta = meta.map_or(MUSE_GLIMMER_DEFAULT_ROPE_THETA, |m| m.rope_theta);
        let use_ij_pos_encoding = meta.is_none_or(|m| m.use_ij_pos_encoding);
        let max_image_tokens = meta.map_or(MUSE_GLIMMER_DEFAULT_MAX_IMAGE_TOKENS, |m| {
            m.max_image_tokens
        });

        let mut blocks = Vec::with_capacity(num_layers);
        let mut intermediate_size = 0usize;
        for l in 0..num_layers {
            let p = format!("vision.layers.{l}");
            let fc1 = req_linear(arena, &format!("{p}.mlp.fc1"))?;
            if l == 0 {
                intermediate_size = fc1.out_features as usize;
            }
            let is_full = meta
                .and_then(|m| m.layer_is_full_attention.get(l).copied())
                .unwrap_or_else(|| (l + 1).is_multiple_of(4) || l + 1 == num_layers);
            blocks.push(MuseGlimmerVitBlock {
                norm1: req_ln(arena, &format!("{p}.norm1"))?,
                qkv: req_linear(arena, &format!("{p}.attn.qkv"))?,
                proj: req_linear(arena, &format!("{p}.attn.proj"))?,
                norm2: req_ln(arena, &format!("{p}.norm2"))?,
                fc1,
                fc2: req_linear(arena, &format!("{p}.mlp.fc2"))?,
                is_full_attention: is_full,
            });
        }

        let adapter_hidden_size = adapter_fc2.out_features as usize;
        let text_hidden_size = projection.out_features as usize;
        info!(
            layers = num_layers,
            hidden_size,
            intermediate_size,
            num_heads,
            head_dim,
            patch_size,
            temporal_patch_size,
            merge_size,
            window_size,
            pos_grid_side,
            use_ij_pos_encoding,
            adapter_hidden_size,
            text_hidden_size,
            "loaded pure-CUDA Muse-Glimmer 1.5 VisionTower (FP32 residual + FP16 TensorCore)"
        );

        Ok(Some(Self {
            hidden_size,
            intermediate_size,
            num_heads,
            head_dim,
            patch_size,
            temporal_patch_size,
            merge_size,
            window_size,
            pos_embed_grid_size: pos_grid_side,
            adapter_hidden_size,
            text_hidden_size,
            norm_eps,
            rope_theta,
            use_ij_pos_encoding,
            max_image_tokens,
            pos_table_f32,
            patch_embedding,
            ln_pre,
            blocks,
            ln_post,
            adapter_fc1,
            adapter_fc2,
            projection,
        }))
    }

    /// Encodes a batch of pre-resized RGB images into RAW FP16 projected embeddings
    /// `[total_merged_tokens, text_hidden_size]` (before `perception_emb_norm`), returning
    /// `(device_ptr, total_merged_tokens)`.
    pub fn encode_batch(
        &self,
        sess: &Session,
        ws: &mut MuseGlimmerVisionWorkspace,
        images: &[&RgbImage],
        stream: OnecatStream,
    ) -> Result<(DevicePtr, usize)> {
        if images.is_empty() {
            return Ok((DevicePtr::null(), 0));
        }
        let patch_dim = 3 * self.temporal_patch_size * self.patch_size * self.patch_size;
        let host = MuseGlimmerHostBatch::prepare(
            images,
            self.patch_size,
            self.temporal_patch_size,
            self.merge_size,
            self.window_size,
            self.head_dim,
            self.rope_theta,
            &self.pos_table_f32,
            self.pos_embed_grid_size,
            self.hidden_size,
            self.use_ij_pos_encoding,
        )?;
        let num_images = images.len();
        let num_windows = host.cu_window.len().saturating_sub(1);
        ws.ensure_capacity(
            sess,
            self,
            host.total_patches,
            host.total_merged,
            num_images,
            num_windows,
        )?;

        let d_raw_rgb = req_buf(&ws.d_raw_rgb, "d_raw_rgb")?;
        let d_patch_fp16 = req_buf(&ws.d_patch_fp16, "d_patch_fp16")?;
        let d_patch_emb_f32 = req_buf(&ws.d_patch_emb_f32, "d_patch_emb_f32")?;
        let d_pos_emb_f32 = req_buf(&ws.d_pos_emb_f32, "d_pos_emb_f32")?;
        let d_hidden_f32 = req_buf(&ws.d_hidden_f32, "d_hidden_f32")?;
        let d_normed_fp16 = req_buf(&ws.d_normed_fp16, "d_normed_fp16")?;
        let d_unperm_fp16 = req_buf(&ws.d_unperm_fp16, "d_unperm_fp16")?;
        let d_qkv = req_buf(&ws.d_qkv, "d_qkv")?;
        let d_q = req_buf(&ws.d_q, "d_q")?;
        let d_k = req_buf(&ws.d_k, "d_k")?;
        let d_v = req_buf(&ws.d_v, "d_v")?;
        let d_attn_out = req_buf(&ws.d_attn_out, "d_attn_out")?;
        let d_mlp = req_buf(&ws.d_mlp, "d_mlp")?;
        let d_rope_cos = req_buf(&ws.d_rope_cos, "d_rope_cos")?;
        let d_rope_sin = req_buf(&ws.d_rope_sin, "d_rope_sin")?;
        let d_inv_perm = req_buf(&ws.d_inv_perm, "d_inv_perm")?;
        let d_cu_global = req_buf(&ws.d_cu_global, "d_cu_global")?;
        let d_cu_window = req_buf(&ws.d_cu_window, "d_cu_window")?;
        let d_grid_hw = req_buf(&ws.d_grid_hw, "d_grid_hw")?;
        let d_merged = req_buf(&ws.d_merged, "d_merged")?;
        let d_adapter_mid = req_buf(&ws.d_adapter_mid, "d_adapter_mid")?;
        let d_adapter_out = req_buf(&ws.d_adapter_out, "d_adapter_out")?;
        let d_proj_out = req_buf(&ws.d_proj_out, "d_proj_out")?;

        d_raw_rgb.copy_from_host_slice(&host.raw_rgb, stream)?;
        d_pos_emb_f32.copy_from_host_slice(&host.pos_emb_f32, stream)?;
        d_rope_cos.copy_from_host_slice(&host.rope_cos, stream)?;
        d_rope_sin.copy_from_host_slice(&host.rope_sin, stream)?;
        d_cu_global.copy_from_host_slice(&host.cu_global, stream)?;
        d_cu_window.copy_from_host_slice(&host.cu_window, stream)?;
        d_grid_hw.copy_from_host_slice(&host.grid_hw, stream)?;
        if host.any_non_identity {
            d_inv_perm.copy_from_host_slice(&host.inv_perm, stream)?;
        }

        let n_p = host.total_patches as i32;
        let h = self.hidden_size as i32;
        let inter = self.intermediate_size as i32;
        let any_non_identity = host.any_non_identity;
        let total_merged = host.total_merged;

        // 1. Normalize & patchify uint8 -> FP16 `[N, C=3, T=2, 14, 14]`.
        ops_vision::normalize_patchify_fp16(
            &OnecatVisionPatchifyDesc {
                src_rgb_u8: d_raw_rgb.as_ptr().cast::<u8>(),
                dst_fp16: d_patch_fp16.as_mut_ptr(),
                num_patches: n_p,
                patch_dim: patch_dim as i32,
                mean_r: MUSE_GLIMMER_MEAN[0],
                mean_g: MUSE_GLIMMER_MEAN[1],
                mean_b: MUSE_GLIMMER_MEAN[2],
                std_r: MUSE_GLIMMER_STD[0],
                std_g: MUSE_GLIMMER_STD[1],
                std_b: MUSE_GLIMMER_STD[2],
                dst_channel_first: true,
            },
            stream,
        )?;

        // 2. Patch embedding GEMM (FP16 -> FP32) + fused `(patch_emb + pos_emb)` -> `ln_pre` (FP32).
        run_gemm_fp16(
            sess,
            DevicePtr::from_buf(d_patch_fp16),
            &self.patch_embedding,
            DeviceMutPtr::from_buf(d_patch_emb_f32),
            n_p,
            0.0,
            true,
            stream,
        )?;
        run_ln_fp32(
            DevicePtr::from_buf(d_patch_emb_f32),
            Some(DevicePtr::from_buf(d_pos_emb_f32)),
            &self.ln_pre,
            DeviceMutPtr::from_buf(d_hidden_f32),
            n_p,
            h,
            self.norm_eps,
            true,
            stream,
        )?;

        // 3. 50 ViT transformer blocks (FP32 residual stream + FP16 TensorCore GEMM / D=96 SDPA).
        let sdpa_scale = 1.0f32 / (self.head_dim as f32).sqrt();
        for blk in &self.blocks {
            run_ln_fp32(
                DevicePtr::from_buf(d_hidden_f32),
                None,
                &blk.norm1,
                DeviceMutPtr::from_buf(d_normed_fp16),
                n_p,
                h,
                self.norm_eps,
                false,
                stream,
            )?;
            run_gemm_fp16(
                sess,
                DevicePtr::from_buf(d_normed_fp16),
                &blk.qkv,
                DeviceMutPtr::from_buf(d_qkv),
                n_p,
                0.0,
                false,
                stream,
            )?;
            ops_tensor::split_4way_fp16(
                &OnecatSplit4WayDesc {
                    src: d_qkv.as_ptr(),
                    out0: d_q.as_mut_ptr(),
                    out1: d_k.as_mut_ptr(),
                    out2: d_v.as_mut_ptr(),
                    out3: ptr::null_mut(),
                    num_tokens: n_p,
                    d0: h,
                    d1: h,
                    d2: h,
                    d3: 0,
                },
                stream,
            )?;
            ops_vision::rope_2d_fp16(
                &OnecatVisionRope2dDesc {
                    q_inout: d_q.as_mut_ptr(),
                    k_inout: d_k.as_mut_ptr(),
                    rotary_pos_cos: d_rope_cos.as_ptr().cast::<f32>(),
                    rotary_pos_sin: d_rope_sin.as_ptr().cast::<f32>(),
                    total_tokens: n_p,
                    num_heads: self.num_heads as i32,
                    head_dim: self.head_dim as i32,
                    neox_style: true,
                    ..Default::default()
                },
                stream,
            )?;
            let (cu_ptr, n_segs) = if blk.is_full_attention {
                (d_cu_global.as_ptr().cast::<i32>(), num_images as i32)
            } else {
                (d_cu_window.as_ptr().cast::<i32>(), num_windows as i32)
            };
            ops_vision::varlen_sdpa_fp16(
                &OnecatVisionSdpaDesc {
                    q: d_q.as_ptr(),
                    k: d_k.as_ptr(),
                    v: d_v.as_ptr(),
                    cu_seqlens: cu_ptr,
                    output: d_attn_out.as_mut_ptr(),
                    total_tokens: n_p,
                    num_images: n_segs,
                    num_heads: self.num_heads as i32,
                    head_dim: self.head_dim as i32,
                    softmax_scale: sdpa_scale,
                },
                stream,
            )?;
            // `attn.proj` directly accumulates into FP32 residual (`beta = 1.0, out_fp32 = true`).
            run_gemm_fp16(
                sess,
                DevicePtr::from_buf(d_attn_out),
                &blk.proj,
                DeviceMutPtr::from_buf(d_hidden_f32),
                n_p,
                1.0,
                true,
                stream,
            )?;

            run_ln_fp32(
                DevicePtr::from_buf(d_hidden_f32),
                None,
                &blk.norm2,
                DeviceMutPtr::from_buf(d_normed_fp16),
                n_p,
                h,
                self.norm_eps,
                false,
                stream,
            )?;
            run_gemm_fp16(
                sess,
                DevicePtr::from_buf(d_normed_fp16),
                &blk.fc1,
                DeviceMutPtr::from_buf(d_mlp),
                n_p,
                0.0,
                false,
                stream,
            )?;
            ops_vision::gelu_erf_fp16(
                DevicePtr::from_buf(d_mlp),
                DeviceMutPtr::from_buf(d_mlp),
                (n_p as i64) * (inter as i64),
                stream,
            )?;
            // `mlp.fc2` directly accumulates into FP32 residual (handles layer-49 ~196k peak!).
            run_gemm_fp16(
                sess,
                DevicePtr::from_buf(d_mlp),
                &blk.fc2,
                DeviceMutPtr::from_buf(d_hidden_f32),
                n_p,
                1.0,
                true,
                stream,
            )?;
        }

        // 4. `ln_post` (FP32 -> FP16; token-wise, so commutes with `inv_perm`) + optional un-permute.
        run_ln_fp32(
            DevicePtr::from_buf(d_hidden_f32),
            None,
            &self.ln_post,
            DeviceMutPtr::from_buf(d_normed_fp16),
            n_p,
            h,
            self.norm_eps,
            false,
            stream,
        )?;
        let raster_ptr = if any_non_identity {
            ops_tensor::qpn_gather_rows_fp16(
                DevicePtr::from_buf(d_normed_fp16),
                DevicePtr::from_buf(d_inv_perm),
                DeviceMutPtr::from_buf(d_unperm_fp16),
                n_p,
                h,
                stream,
            )?;
            DevicePtr::from_buf(d_unperm_fp16)
        } else {
            DevicePtr::from_buf(d_normed_fp16)
        };

        // 5. 2x2 Spatial merge -> `adapter.fc1` -> erf GELU -> `adapter.fc2` -> erf GELU -> `projection`.
        ops_vision::spatial_merge_fp16(
            &OnecatVisionSpatialMergeDesc {
                input: raster_ptr.as_ptr(),
                output: d_merged.as_mut_ptr(),
                grid_hw: d_grid_hw.as_ptr().cast::<i32>(),
                cu_seqlens: d_cu_global.as_ptr().cast::<i32>(),
                num_images: num_images as i32,
                num_patches: n_p,
                hidden_size: h,
                merge_size: self.merge_size as i32,
            },
            stream,
        )?;
        let m_toks = total_merged as i32;
        let ad_h = self.adapter_hidden_size as i64;
        run_gemm_fp16(
            sess,
            DevicePtr::from_buf(d_merged),
            &self.adapter_fc1,
            DeviceMutPtr::from_buf(d_adapter_mid),
            m_toks,
            0.0,
            false,
            stream,
        )?;
        ops_vision::gelu_erf_fp16(
            DevicePtr::from_buf(d_adapter_mid),
            DeviceMutPtr::from_buf(d_adapter_mid),
            (m_toks as i64) * ad_h,
            stream,
        )?;
        run_gemm_fp16(
            sess,
            DevicePtr::from_buf(d_adapter_mid),
            &self.adapter_fc2,
            DeviceMutPtr::from_buf(d_adapter_out),
            m_toks,
            0.0,
            false,
            stream,
        )?;
        ops_vision::gelu_erf_fp16(
            DevicePtr::from_buf(d_adapter_out),
            DeviceMutPtr::from_buf(d_adapter_out),
            (m_toks as i64) * ad_h,
            stream,
        )?;
        run_gemm_fp16(
            sess,
            DevicePtr::from_buf(d_adapter_out),
            &self.projection,
            DeviceMutPtr::from_buf(d_proj_out),
            m_toks,
            0.0,
            false,
            stream,
        )?;

        Ok((ws.proj_out_ptr()?, total_merged))
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gemm_fp16(
    sess: &Session,
    a: DevicePtr,
    lin: &VisionLinear,
    c: DeviceMutPtr,
    m: i32,
    beta: f32,
    out_fp32: bool,
    stream: OnecatStream,
) -> Result<()> {
    ops_linear::gemm_fp16(
        sess,
        &OnecatGemmFp16Desc {
            a: a.as_ptr(),
            b: lin.weight.as_ptr(),
            bias: lin.bias.map_or(ptr::null(), DevicePtr::as_ptr),
            c: c.as_mut_ptr(),
            m,
            n: lin.out_features,
            k: lin.in_features,
            alpha: 1.0,
            beta,
            out_fp32,
            accumulate_fp32: true,
        },
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_ln_fp32(
    input: DevicePtr,
    residual_in: Option<DevicePtr>,
    ln: &VisionLayerNormWeights,
    output: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    eps: f32,
    out_fp32: bool,
    stream: OnecatStream,
) -> Result<()> {
    ops_vision::layernorm_fp32(
        &OnecatVisionLayerNormDesc {
            input: input.as_ptr(),
            residual_in: residual_in.map_or(ptr::null(), DevicePtr::as_ptr),
            gamma: ln.gamma.as_ptr(),
            beta: ln.beta.map_or(ptr::null(), DevicePtr::as_ptr),
            output: output.as_mut_ptr(),
            residual_out: ptr::null_mut(),
            num_tokens,
            hidden_size,
            eps,
        },
        out_fp32,
        stream,
    )
}

#[cfg(test)]
#[path = "muse_glimmer_vit_tests.rs"]
mod parity_tests;
