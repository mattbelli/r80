// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Meta Muse-Glimmer 1.5 Vision Geometry, Lanczos Resize, Sparse Window
// Permutation, Exact `F.grid_sample(padding="zeros")` Pos-Emb Interpolation, and 1-Indexed 2D RoPE.
// Strictly zero `unsafe`, zero `.unwrap()/.expect()`.

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::load::VisionModelMetadata;
use crate::preprocess::RgbImage;

/// Populates `VisionModelMetadata` for `VisionArch::MuseGlimmer` from `config.json` & `processor_config.json`.
pub(crate) fn populate_muse_glimmer_metadata(
    meta: &mut VisionModelMetadata,
    root: &Value,
    vc: Option<&Value>,
    proc_cfg: Option<&Value>,
) {
    let tok_id = |key: &str| -> Option<i32> {
        root.get(key)
            .or_else(|| root.get("text_config").and_then(|t| t.get(key)))
            .and_then(Value::as_i64)
            .map(|v| v as i32)
    };
    meta.patch_size = vc
        .and_then(|v| v.get("patch_size"))
        .and_then(Value::as_u64)
        .filter(|&p| p > 0)
        .map_or(MUSE_GLIMMER_DEFAULT_PATCH_SIZE, |p| p as usize);
    meta.temporal_patch_size = vc
        .and_then(|v| v.get("temporal_patch_size"))
        .and_then(Value::as_u64)
        .filter(|&t| t > 0)
        .map_or(MUSE_GLIMMER_DEFAULT_TEMPORAL_PATCH_SIZE, |t| t as usize);
    meta.merge_size = vc
        .and_then(|v| {
            v.get("adapter_merge_size")
                .or_else(|| v.get("spatial_merge_size"))
                .or_else(|| v.get("downsample_ratio"))
        })
        .and_then(Value::as_u64)
        .filter(|&m| m > 0)
        .map_or(MUSE_GLIMMER_DEFAULT_MERGE_SIZE, |m| m as usize);
    meta.vision_start_token_id = tok_id("image_start_token_id")
        .or_else(|| tok_id("vision_start_token_id"))
        .unwrap_or(MUSE_GLIMMER_IMAGE_START_TOKEN_ID);
    meta.image_token_id = tok_id("image_token_id").unwrap_or(MUSE_GLIMMER_IMAGE_TOKEN_ID);
    meta.vision_end_token_id = tok_id("image_end_token_id")
        .or_else(|| tok_id("vision_end_token_id"))
        .unwrap_or(MUSE_GLIMMER_IMAGE_END_TOKEN_ID);
    let proc_max = proc_cfg
        .and_then(|p| {
            p.get("image_processor")
                .and_then(|ip| ip.get("max_image_tokens"))
                .or_else(|| p.get("max_image_tokens"))
                .and_then(Value::as_u64)
        })
        .filter(|&v| v > 0)
        .map(|v| v as usize);
    meta.max_image_tokens = proc_max
        .or_else(|| (meta.max_image_tokens > 0).then_some(meta.max_image_tokens))
        .unwrap_or(MUSE_GLIMMER_DEFAULT_MAX_IMAGE_TOKENS);
    let cell = meta.patch_size * meta.merge_size;
    meta.min_pixels = cell * cell;
    meta.max_pixels = meta.max_image_tokens.saturating_mul(cell * cell);
}

/// Muse-Glimmer 1.5 special multimodal token IDs (`tokenizer.json`).
pub const MUSE_GLIMMER_IMAGE_START_TOKEN_ID: i32 = 200_080;
pub const MUSE_GLIMMER_IMAGE_END_TOKEN_ID: i32 = 200_081;
pub const MUSE_GLIMMER_IMAGE_TOKEN_ID: i32 = 200_092;
pub const MUSE_GLIMMER_DEFAULT_PATCH_SIZE: usize = 14;
pub const MUSE_GLIMMER_DEFAULT_TEMPORAL_PATCH_SIZE: usize = 2;
pub const MUSE_GLIMMER_DEFAULT_MERGE_SIZE: usize = 2;
pub const MUSE_GLIMMER_DEFAULT_WINDOW_SIZE: usize = 32;
pub const MUSE_GLIMMER_DEFAULT_MAX_IMAGE_TOKENS: usize = 4096;
pub const MUSE_GLIMMER_DEFAULT_ROPE_THETA: f64 = 10_000.0;
pub const MUSE_GLIMMER_DEFAULT_NORM_EPS: f32 = 1e-5;
pub const MUSE_GLIMMER_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
pub const MUSE_GLIMMER_STD: [f32; 3] = [0.5, 0.5, 0.5];

/// Planned resized Muse-Glimmer image geometry aligned to `patch_size * merge_size` (`28`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseGlimmerGrid {
    pub width: usize,
    pub height: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub merged_h: usize,
    pub merged_w: usize,
}

impl MuseGlimmerGrid {
    #[inline]
    pub fn num_patches(self) -> usize {
        self.grid_h * self.grid_w
    }

    #[inline]
    pub fn num_merged_tokens(self) -> usize {
        self.merged_h * self.merged_w
    }
}

/// Exact aspect-ratio-preserving grid planner matching HuggingFace `MuseGlimmerImageProcessor`
/// (`get_aspect_ratio_preserving_size`) and `llama.cpp::muse_glimmer_grid_size`.
pub fn plan_muse_glimmer_grid(
    orig_h: usize,
    orig_w: usize,
    patch_size: usize,
    merge_size: usize,
    max_tokens: usize,
) -> Result<MuseGlimmerGrid> {
    if orig_h == 0 || orig_w == 0 {
        bail!("Muse-Glimmer image dimensions must be positive (got {orig_h}x{orig_w})");
    }
    let ps = patch_size.max(1);
    let ms = merge_size.max(1);
    let patch_hw = ps * ms;
    let cap = max_tokens.max(1);

    let mut i_nph = (orig_h as f64) / (patch_hw as f64);
    let mut i_npw = (orig_w as f64) / (patch_hw as f64);
    let ratio = if i_nph > 0.0 { i_npw / i_nph } else { 1.0 };
    if i_nph * i_npw > (cap as f64) {
        i_nph = ((cap as f64) / ratio).sqrt();
        i_npw = i_nph * ratio;
    }

    let hs = [i_nph.floor() as usize, i_nph.ceil() as usize];
    let ws = [i_npw.floor() as usize, i_npw.ceil() as usize];
    let target_ar = (orig_h as f64) / (orig_w as f64);

    let mut best: Option<(usize, usize, f64)> = None;
    for &nph in &hs {
        for &npw in &ws {
            if nph < 1 || npw < 1 || nph.saturating_mul(npw) > cap {
                continue;
            }
            let d = ((nph as f64) / (npw as f64) - target_ar).abs();
            let better = match best {
                None => true,
                Some((bh, bw, bd)) => d < bd || (d == bd && nph * npw > bh * bw),
            };
            if better {
                best = Some((nph, npw, d));
            }
        }
    }

    let (merged_h, merged_w) = match best {
        Some((bh, bw, _)) => (bh, bw),
        None => (
            (i_nph.round() as usize).max(1),
            (i_npw.round() as usize).max(1),
        ),
    };
    Ok(MuseGlimmerGrid {
        width: merged_w * patch_hw,
        height: merged_h * patch_hw,
        grid_h: merged_h * ms,
        grid_w: merged_w * ms,
        merged_h,
        merged_w,
    })
}

/// Resizes an `RgbImage` directly (no padding) with Lanczos3 filter matching PIL `resample=1`.
pub fn resize_rgb_lanczos(img: &RgbImage, target_h: usize, target_w: usize) -> Result<RgbImage> {
    if target_h == 0 || target_w == 0 {
        bail!("resize_rgb_lanczos: target dims must be positive");
    }
    if img.height == target_h && img.width == target_w {
        return Ok(img.clone());
    }
    let src = image::RgbImage::from_raw(img.width as u32, img.height as u32, img.data.clone())
        .context("resize_rgb_lanczos: invalid RGB buffer length")?;
    let resized = image::imageops::resize(
        &src,
        target_w as u32,
        target_h as u32,
        image::imageops::FilterType::Lanczos3,
    );
    RgbImage::new(target_w, target_h, resized.into_raw())
}

/// Sparse 2D window permutation grouping patches into contiguous `window_size x window_size` blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseGlimmerWindowPerm {
    /// `sp_perm[new_idx] = old_raster_idx` (`0..grid_h*grid_w`).
    pub sp_perm: Vec<usize>,
    /// `inv_perm[old_raster_idx] = new_idx` (inverse bijection).
    pub inv_perm: Vec<i32>,
    /// Token count per spatial window (sums to `grid_h * grid_w`).
    pub window_lens: Vec<i32>,
    /// `true` iff `sp_perm` is strictly identity (single window: `grid_h <= win && grid_w <= win`).
    pub is_identity: bool,
}

/// Builds the sparse window-attention permutation (`sp_perm`, `inv_perm`, `window_lens`).
pub fn build_muse_glimmer_window_perm(
    grid_h: usize,
    grid_w: usize,
    window_size: usize,
) -> Result<MuseGlimmerWindowPerm> {
    if grid_h == 0 || grid_w == 0 || window_size == 0 {
        bail!("invalid window perm dims ({grid_h}x{grid_w}, win={window_size})");
    }
    let n = grid_h
        .checked_mul(grid_w)
        .context("window perm patch count overflow")?;
    let mut sp_perm = Vec::with_capacity(n);
    let mut inv_perm = vec![0i32; n];
    let mut window_lens = Vec::new();
    for wy in (0..grid_h).step_by(window_size) {
        let ey = (wy + window_size).min(grid_h);
        for wx in (0..grid_w).step_by(window_size) {
            let ex = (wx + window_size).min(grid_w);
            let mut cnt = 0i32;
            for y in wy..ey {
                let row_off = y * grid_w;
                for x in wx..ex {
                    let old_idx = row_off + x;
                    let new_idx = sp_perm.len();
                    sp_perm.push(old_idx);
                    inv_perm[old_idx] = new_idx as i32;
                    cnt += 1;
                }
            }
            window_lens.push(cnt);
        }
    }
    let is_identity = grid_h <= window_size && grid_w <= window_size;
    Ok(MuseGlimmerWindowPerm {
        sp_perm,
        inv_perm,
        window_lens,
        is_identity,
    })
}

/// Packs `img` RGB pixels directly in `sp_perm` patch order as `[N, temporal * P * P * 3]` u8
/// (pixel order `(t, py, px)` with interleaved RGB, ready for `normalize_patchify_fp16(CHW)`).
pub fn pack_muse_glimmer_patches_permuted(
    img: &RgbImage,
    patch_size: usize,
    temporal_patch_size: usize,
    sp_perm: &[usize],
) -> Result<Vec<u8>> {
    if patch_size == 0 || temporal_patch_size == 0 {
        bail!("patch_size and temporal_patch_size must be > 0");
    }
    if !img.height.is_multiple_of(patch_size) || !img.width.is_multiple_of(patch_size) {
        bail!(
            "Muse-Glimmer image {}x{} not divisible by patch_size={patch_size}",
            img.height,
            img.width
        );
    }
    let grid_h = img.height / patch_size;
    let grid_w = img.width / patch_size;
    if sp_perm.len() != grid_h * grid_w {
        bail!(
            "sp_perm len {} != grid_h*grid_w ({}*{})",
            sp_perm.len(),
            grid_h,
            grid_w
        );
    }
    let frame_patch_bytes = patch_size * patch_size * 3;
    let row_stride = img.width * 3;
    let patch_bytes = frame_patch_bytes * temporal_patch_size;
    let mut out = Vec::with_capacity(sp_perm.len() * patch_bytes);

    for &old_idx in sp_perm {
        let py_blk = old_idx / grid_w;
        let px_blk = old_idx % grid_w;
        let y0 = py_blk * patch_size;
        let x0 = px_blk * patch_size;
        let start_out = out.len();
        for dy in 0..patch_size {
            let src_off = (y0 + dy) * row_stride + x0 * 3;
            out.extend_from_slice(&img.data[src_off..src_off + patch_size * 3]);
        }
        // Duplicate static still frame across remaining temporal slots (`T = 2`).
        for _ in 1..temporal_patch_size {
            out.extend_from_within(start_out..start_out + frame_patch_bytes);
        }
    }
    Ok(out)
}

/// Bilinearly interpolates `[side * side, hidden_size]` FP32 position embedding table to
/// `(grid_h, grid_w)` with exact PyTorch `F.grid_sample(mode="bilinear", align_corners=False,
/// padding_mode="zeros")` semantics, emitted in `sp_perm` order (`[N, hidden_size]` FP32).
///
/// For Muse-Glimmer 1.5 (`use_ij_pos_encoding == true`), `(grid_h, grid_w)` are NOT swapped.
/// For legacy Muse-Glimmer 1.0 (`use_ij_pos_encoding == false`), matches upstream `(w, h)` swap.
#[allow(clippy::too_many_arguments)]
pub fn interpolate_muse_glimmer_pos_embed_f32(
    table_f32: &[f32],
    side: usize,
    hidden_size: usize,
    grid_h: usize,
    grid_w: usize,
    use_ij_pos_encoding: bool,
    sp_perm: &[usize],
    out: &mut Vec<f32>,
) -> Result<()> {
    let expected = side
        .checked_mul(side)
        .and_then(|s2| s2.checked_mul(hidden_size))
        .context("pos_embed table size overflow")?;
    if side == 0 || hidden_size == 0 || table_f32.len() != expected {
        bail!(
            "pos_embed table len {} != expected {expected} ({side}x{side}x{hidden_size})",
            table_f32.len()
        );
    }
    if sp_perm.len() != grid_h * grid_w {
        bail!(
            "pos_embed sp_perm len {} != grid_h*grid_w ({}*{})",
            sp_perm.len(),
            grid_h,
            grid_w
        );
    }
    let (eff_h, eff_w) = if use_ij_pos_encoding {
        (grid_h, grid_w)
    } else {
        (grid_w, grid_h)
    };
    let scale_h = (side as f64) / (eff_h as f64);
    let scale_w = (side as f64) / (eff_w as f64);
    let side_i = side as isize;
    let d = hidden_size;
    out.reserve(sp_perm.len() * d);

    for &orig_idx in sp_perm {
        let r = orig_idx / eff_w;
        let c = orig_idx % eff_w;
        let gy = ((r as f64) + 0.5) * scale_h - 0.5;
        let gx = ((c as f64) + 0.5) * scale_w - 0.5;

        let y0 = gy.floor() as isize;
        let x0 = gx.floor() as isize;
        let y1 = y0 + 1;
        let x1 = x0 + 1;
        let wy1 = (gy - (y0 as f64)) as f32;
        let wx1 = (gx - (x0 as f64)) as f32;
        let wy0 = 1.0f32 - wy1;
        let wx0 = 1.0f32 - wx1;

        let corners = [
            (y0, x0, wy0 * wx0),
            (y0, x1, wy0 * wx1),
            (y1, x0, wy1 * wx0),
            (y1, x1, wy1 * wx1),
        ];
        let base = out.len();
        out.resize(base + d, 0.0f32);
        let dst = &mut out[base..base + d];
        for (cy, cx, w) in corners {
            if cy >= 0 && cy < side_i && cx >= 0 && cx < side_i && w != 0.0 {
                let row = ((cy as usize) * side + (cx as usize)) * d;
                let src = &table_f32[row..row + d];
                for k in 0..d {
                    dst[k] += w * src[k];
                }
            }
        }
    }
    Ok(())
}

/// Appends Muse-Glimmer 1-indexed 2D RoPE `(cos, sin)` (`[N, head_dim / 2]`, width freqs first
/// then height freqs, in `sp_perm` order) matching `onecat_vision_rope_2d_fp16(neox_style=true)`.
pub fn append_muse_glimmer_rope_2d(
    grid_h: usize,
    grid_w: usize,
    sp_perm: &[usize],
    head_dim: usize,
    theta: f64,
    cos_out: &mut Vec<f32>,
    sin_out: &mut Vec<f32>,
) -> Result<()> {
    if head_dim == 0 || !head_dim.is_multiple_of(4) {
        bail!("Muse-Glimmer 2D RoPE requires head_dim divisible by 4 (got {head_dim})");
    }
    if sp_perm.len() != grid_h * grid_w {
        bail!(
            "RoPE sp_perm len {} != {}*{}",
            sp_perm.len(),
            grid_h,
            grid_w
        );
    }
    let half_dim = head_dim / 2;
    let quarter = half_dim / 2;
    let inv_freq: Vec<f64> = (0..quarter)
        .map(|j| 1.0 / theta.powf((2 * j) as f64 / (half_dim as f64)))
        .collect();

    cos_out.reserve(sp_perm.len() * half_dim);
    sin_out.reserve(sp_perm.len() * half_dim);
    for &orig_idx in sp_perm {
        let w_pos = ((orig_idx % grid_w) + 1) as f64;
        let h_pos = ((orig_idx / grid_w) + 1) as f64;
        for &freq in &inv_freq {
            let aw = w_pos * freq;
            cos_out.push(aw.cos() as f32);
            sin_out.push(aw.sin() as f32);
        }
        for &freq in &inv_freq {
            let ah = h_pos * freq;
            cos_out.push(ah.cos() as f32);
            sin_out.push(ah.sin() as f32);
        }
    }
    Ok(())
}

/// Host-staged batch inputs prepared in sparse-window (`sp_perm`) order for `MuseGlimmerVisionTower`.
pub(crate) struct MuseGlimmerHostBatch {
    pub raw_rgb: Vec<u8>,
    pub pos_emb_f32: Vec<f32>,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
    pub cu_global: Vec<i32>,
    pub cu_window: Vec<i32>,
    pub grid_hw: Vec<i32>,
    pub inv_perm: Vec<i32>,
    pub any_non_identity: bool,
    pub total_patches: usize,
    pub total_merged: usize,
}

impl MuseGlimmerHostBatch {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        images: &[&RgbImage],
        patch_size: usize,
        temporal_patch_size: usize,
        merge_size: usize,
        window_size: usize,
        head_dim: usize,
        rope_theta: f64,
        pos_table_f32: &[f32],
        pos_grid_side: usize,
        hidden_size: usize,
        use_ij_pos_encoding: bool,
    ) -> Result<Self> {
        let mult = patch_size * merge_size;
        let m2 = merge_size * merge_size;
        let mut raw_rgb = Vec::new();
        let mut pos_emb_f32 = Vec::new();
        let mut rope_cos = Vec::new();
        let mut rope_sin = Vec::new();
        let mut cu_global = Vec::with_capacity(images.len() + 1);
        cu_global.push(0i32);
        let mut cu_window = vec![0i32];
        let mut grid_hw = Vec::with_capacity(images.len() * 2);
        let mut inv_perm = Vec::new();
        let mut any_non_identity = false;
        let mut total_patches = 0usize;
        let mut total_merged = 0usize;

        for img in images {
            if !img.height.is_multiple_of(mult) || !img.width.is_multiple_of(mult) {
                bail!(
                    "Muse-Glimmer vision image {}x{} not divisible by patch*merge={mult}",
                    img.height,
                    img.width
                );
            }
            let gh = img.height / patch_size;
            let gw = img.width / patch_size;
            let n_p = gh * gw;
            let perm = build_muse_glimmer_window_perm(gh, gw, window_size)?;
            if !perm.is_identity {
                any_non_identity = true;
            }
            let patches = pack_muse_glimmer_patches_permuted(
                img,
                patch_size,
                temporal_patch_size,
                &perm.sp_perm,
            )?;
            raw_rgb.extend_from_slice(&patches);
            interpolate_muse_glimmer_pos_embed_f32(
                pos_table_f32,
                pos_grid_side,
                hidden_size,
                gh,
                gw,
                use_ij_pos_encoding,
                &perm.sp_perm,
                &mut pos_emb_f32,
            )?;
            append_muse_glimmer_rope_2d(
                gh,
                gw,
                &perm.sp_perm,
                head_dim,
                rope_theta,
                &mut rope_cos,
                &mut rope_sin,
            )?;
            let base = total_patches as i32;
            inv_perm.extend(perm.inv_perm.iter().map(|&idx| base + idx));
            let mut w_off = *cu_window.last().unwrap_or(&0);
            for &wl in &perm.window_lens {
                w_off += wl;
                cu_window.push(w_off);
            }
            total_patches += n_p;
            total_merged += n_p / m2;
            cu_global.push(total_patches as i32);
            grid_hw.push(gh as i32);
            grid_hw.push(gw as i32);
        }

        Ok(Self {
            raw_rgb,
            pos_emb_f32,
            rope_cos,
            rope_sin,
            cu_global,
            cu_window,
            grid_hw,
            inv_perm,
            any_non_identity,
            total_patches,
            total_merged,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_planner_matches_aspect_ratio_and_token_cap() {
        let g1 = plan_muse_glimmer_grid(336, 672, 14, 2, 4096).unwrap();
        assert_eq!((g1.height, g1.width), (336, 672));
        assert_eq!((g1.grid_h, g1.grid_w), (24, 48));
        assert_eq!(g1.num_merged_tokens(), 288);

        let g2 = plan_muse_glimmer_grid(4000, 2000, 14, 2, 4096).unwrap();
        assert!(g2.num_merged_tokens() <= 4096);
        assert_eq!(g2.height % 28, 0);
        assert_eq!(g2.width % 28, 0);
        assert!(g2.height > g2.width);

        let tiny = plan_muse_glimmer_grid(10, 10, 14, 2, 4096).unwrap();
        assert_eq!((tiny.height, tiny.width), (28, 28));
        assert_eq!(tiny.num_merged_tokens(), 1);
    }

    #[test]
    fn window_perm_is_bijection_and_groups_multi_window_grids() {
        let single = build_muse_glimmer_window_perm(24, 32, 32).unwrap();
        assert!(single.is_identity);
        assert_eq!(single.window_lens, vec![24 * 32]);

        let multi = build_muse_glimmer_window_perm(40, 72, 32).unwrap();
        assert!(!multi.is_identity);
        // Windows: rows [32, 8] x cols [32, 32, 8] = 6 windows
        assert_eq!(
            multi.window_lens,
            vec![32 * 32, 32 * 32, 32 * 8, 8 * 32, 8 * 32, 8 * 8]
        );
        assert_eq!(multi.window_lens.iter().sum::<i32>() as usize, 40 * 72);
        for (old_i, &new_i) in multi.inv_perm.iter().enumerate() {
            assert_eq!(multi.sp_perm[new_i as usize], old_i);
        }
    }

    #[test]
    fn pos_emb_interpolation_respects_use_ij_and_zero_padding() {
        // 2x2 table with distinct values per cell: (0,0)=1, (0,1)=2, (1,0)=3, (1,1)=4
        let table = vec![1.0f32, 2.0, 3.0, 4.0];
        let perm = build_muse_glimmer_window_perm(2, 4, 32).unwrap();
        let mut out_ij = Vec::new();
        interpolate_muse_glimmer_pos_embed_f32(
            &table,
            2,
            1,
            2,
            4,
            true,
            &perm.sp_perm,
            &mut out_ij,
        )
        .unwrap();
        let mut out_legacy = Vec::new();
        interpolate_muse_glimmer_pos_embed_f32(
            &table,
            2,
            1,
            2,
            4,
            false,
            &perm.sp_perm,
            &mut out_legacy,
        )
        .unwrap();
        // Top-left (r=0,c=0) under use_ij=true: gy=0.0, gx=-0.25 -> x0=-1 (zero-padded, w=0.25), x1=0 (w=0.75) -> 0.75 * 1.0
        assert!((out_ij[0] - 0.75).abs() < 1e-6);
        // Non-square grid must differ between use_ij=true (1.5) and false (1.0)
        assert!((out_ij[1] - out_legacy[1]).abs() > 1e-3);
    }

    #[test]
    fn rope_2d_is_1_indexed_width_then_height() {
        let perm = build_muse_glimmer_window_perm(2, 3, 32).unwrap();
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        append_muse_glimmer_rope_2d(2, 3, &perm.sp_perm, 96, 10_000.0, &mut cos, &mut sin).unwrap();
        assert_eq!(cos.len(), 6 * 48);
        assert_eq!(sin.len(), 6 * 48);
        // Token (r=0, c=0) -> w_pos=1, h_pos=1 -> freq[0]=1.0 -> cos(1), sin(1) at [0] and [24]
        assert!((cos[0] - 1.0f64.cos() as f32).abs() < 1e-6);
        assert!((sin[0] - 1.0f64.sin() as f32).abs() < 1e-6);
        assert!((cos[24] - 1.0f64.cos() as f32).abs() < 1e-6);
        // Token (r=1, c=2) = idx 5 -> w_pos=3, h_pos=2
        let b = 5 * 48;
        assert!((cos[b] - 3.0f64.cos() as f32).abs() < 1e-6);
        assert!((cos[b + 24] - 2.0f64.cos() as f32).abs() < 1e-6);
    }
}
