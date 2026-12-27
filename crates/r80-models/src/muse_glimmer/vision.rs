// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Muse-Glimmer 1.5 Vision State, Bounded Sub-Batching & LRU Embed Cache.
//
// Features:
//   - Automatically enabled whenever `.1cw` arena contains `vision.patch_embedding.weight`
//   - Zero hardcoded image count cap: sub-batches images in chunks of `<= 4096` merged tokens
//   - Chunked prefill safe: caches full-image RAW FP16 embeddings on chunk 1 so subsequent
//     chunks hit host `VisionEmbedCache` in 0 ms; `-1` out-of-chunk positions are skipped
//   - Scatters RAW pre-`perception_emb_norm` embeddings into `d_residual` BEFORE `embed_norm`
//     so weightless RMSNorm (`eps=1e-5`) runs ONCE on both text and vision tokens while keeping
//     `embed_tokens` raw for DFlash-2
// Strictly zero `unsafe`, zero `.unwrap()/.expect()`.

use anyhow::{Result, bail};
use r80_ops::mem as ops_mem;
use r80_ops::vision as ops_vision;
use r80_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use r80_vision::{MuseGlimmerVisionTower, MuseGlimmerVisionWorkspace, RgbImage};
use r80_weights::{MuseGlimmerVisionPackMeta, WeightArena};

use crate::VisionStepInput;
use crate::blocks::vision_bridge::{VisionCacheKey, VisionEmbedCache};

/// Max merged visual tokens per ViT GPU sub-batch (matches `max_image_tokens = 4096`).
const MAX_VIT_SUBBATCH_MERGED_TOKENS: usize = 4096;

/// VRAM safety reserve for lazy `MuseGlimmerVisionWorkspace` growth (512 MiB).
pub(super) const MUSE_GLIMMER_VISION_SCRATCH_RESERVE_BYTES: usize = 512 * 1024 * 1024;

/// Rank-local Muse-Glimmer Vision state owned by `MuseGlimmerRank`.
pub(super) struct MuseGlimmerVisionState {
    tower: Option<MuseGlimmerVisionTower>,
    ws: MuseGlimmerVisionWorkspace,
    cache: VisionEmbedCache,
    pending: Vec<VisionStepInput>,
    d_scatter_embeds: Option<DeviceBuffer>,
    cap_scatter_elems: usize,
    d_scatter_pos: Option<DeviceBuffer>,
    cap_scatter_pos: usize,
}

impl MuseGlimmerVisionState {
    /// Auto-initializes Muse-Glimmer vision tower from `arena` if vision tensors are present.
    pub(super) fn from_arena(
        arena: &WeightArena,
        meta: Option<&MuseGlimmerVisionPackMeta>,
        stream: OnecatStream,
    ) -> Result<Self> {
        let tower = MuseGlimmerVisionTower::from_arena(arena, meta, stream)?;
        Ok(Self {
            tower,
            ws: MuseGlimmerVisionWorkspace::default(),
            cache: VisionEmbedCache::default(),
            pending: Vec::new(),
            d_scatter_embeds: None,
            cap_scatter_elems: 0,
            d_scatter_pos: None,
            cap_scatter_pos: 0,
        })
    }

    #[inline]
    pub(super) fn has_vision(&self) -> bool {
        self.tower.is_some()
    }

    #[inline]
    pub(super) fn clear_pending(&mut self) {
        self.pending.clear();
    }

    /// Stages multimodal inputs for the upcoming prefill step (zero GPU work on pure decode).
    pub(super) fn stage_prefill(
        &mut self,
        is_pure_decode: bool,
        vision_inputs: &[VisionStepInput],
    ) -> Result<()> {
        self.pending.clear();
        if is_pure_decode || vision_inputs.is_empty() {
            return Ok(());
        }
        if self.tower.is_none() {
            bail!(
                "Muse-Glimmer received {} vision input(s) but this .1cw pack does not contain vision weights",
                vision_inputs.len()
            );
        }
        self.pending.extend(vision_inputs.iter().cloned());
        Ok(())
    }

    fn ensure_scatter_pos(&mut self, sess: &Session, count: usize) -> Result<&DeviceBuffer> {
        let n = count.max(1);
        if n > self.cap_scatter_pos || self.d_scatter_pos.is_none() {
            self.d_scatter_pos = Some(sess.alloc_buffer(n * 4)?);
            self.cap_scatter_pos = n;
        }
        self.d_scatter_pos
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmerVisionState d_scatter_pos missing"))
    }

    fn ensure_scatter_embeds(&mut self, sess: &Session, elems: usize) -> Result<&DeviceBuffer> {
        let n = elems.max(1);
        if n > self.cap_scatter_elems || self.d_scatter_embeds.is_none() {
            self.d_scatter_embeds = Some(sess.alloc_buffer(n * 2)?);
            self.cap_scatter_elems = n;
        }
        self.d_scatter_embeds
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmerVisionState d_scatter_embeds missing"))
    }

    /// Runs Muse-Glimmer ViT on cache misses (sub-batched) and scatters RAW FP16 embeddings into
    /// `d_residual` (`[num_tokens, text_hidden]`) BEFORE `embed_norm` (weightless RMSNorm).
    pub(super) fn encode_and_scatter_if_pending(
        &mut self,
        sess: &Session,
        d_residual: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.pending.is_empty() || num_tokens <= 0 {
            return Ok(());
        }
        let pending = std::mem::take(&mut self.pending);
        let Some(ref tower) = self.tower else {
            bail!("Muse-Glimmer vision tower missing while scattering pending vision inputs");
        };
        let text_h = tower.text_hidden_size;
        let mult = tower.patch_size * tower.merge_size;

        struct PreparedItem<'a> {
            img: &'a RgbImage,
            key: VisionCacheKey,
            merged_tokens: usize,
            positions: &'a [i32],
        }

        let mut items: Vec<PreparedItem<'_>> = Vec::with_capacity(pending.len());
        for vi in &pending {
            if !vi.video_frames.is_empty() {
                bail!("Muse-Glimmer vision currently supports static image inputs");
            }
            let (mh, mw) = match vi.grid_thw {
                Some([_, h, w]) if h > 0 && w > 0 => (h as usize, w as usize),
                _ => {
                    if !vi.image.height.is_multiple_of(mult) || !vi.image.width.is_multiple_of(mult)
                    {
                        bail!(
                            "Muse-Glimmer vision image {}x{} missing grid_thw and not divisible by {mult}",
                            vi.image.height,
                            vi.image.width
                        );
                    }
                    (vi.image.height / mult, vi.image.width / mult)
                }
            };
            let merged_tokens = mh * mw;
            if vi.step_token_positions.len() != merged_tokens {
                bail!(
                    "Muse-Glimmer vision span mismatch: step_token_positions.len()={} != merged_tokens={merged_tokens} ({mh}x{mw})",
                    vi.step_token_positions.len()
                );
            }
            if !vi
                .step_token_positions
                .iter()
                .any(|&p| p >= 0 && p < num_tokens)
            {
                continue;
            }
            let key = VisionCacheKey {
                content_hash: vi.content_hash,
                grid_thw: [1, mh as i32, mw as i32],
            };
            items.push(PreparedItem {
                img: vi.image.as_ref(),
                key,
                merged_tokens,
                positions: &vi.step_token_positions,
            });
        }
        if items.is_empty() {
            return Ok(());
        }

        // 1. Scatter VisionEmbedCache hits directly (0 ViT compute).
        let mut hit_embeds: Vec<u16> = Vec::new();
        let mut hit_pos: Vec<i32> = Vec::new();
        let mut miss_indices: Vec<usize> = Vec::new();
        for (idx, it) in items.iter().enumerate() {
            let expected = it.merged_tokens * text_h;
            if let Some(cached) = self.cache.get(it.key)
                && cached.len() == expected
            {
                hit_embeds.extend_from_slice(cached);
                hit_pos.extend_from_slice(it.positions);
            } else {
                miss_indices.push(idx);
            }
        }
        if !hit_pos.is_empty() {
            let n_hit = hit_pos.len();
            let d_emb = self.ensure_scatter_embeds(sess, hit_embeds.len())?;
            d_emb.copy_from_host_slice(&hit_embeds, stream)?;
            let emb_ptr = DevicePtr::from_buf(d_emb);
            let d_pos = self.ensure_scatter_pos(sess, n_hit)?;
            d_pos.copy_from_host_slice(&hit_pos, stream)?;
            let pos_ptr = DevicePtr::from_buf(d_pos);
            ops_vision::scatter_embed_fp16(
                emb_ptr,
                pos_ptr,
                d_residual,
                n_hit as i32,
                num_tokens,
                text_h as i32,
                stream,
            )?;
        }

        // 2. Sub-batch cache misses into bounded `<= MAX_VIT_SUBBATCH_MERGED_TOKENS` chunks.
        let mut cur = 0usize;
        while cur < miss_indices.len() {
            let sb_start = cur;
            let mut sb_tokens = 0usize;
            while cur < miss_indices.len() {
                let next_t = items[miss_indices[cur]].merged_tokens;
                if sb_tokens > 0 && sb_tokens + next_t > MAX_VIT_SUBBATCH_MERGED_TOKENS {
                    break;
                }
                sb_tokens += next_t;
                cur += 1;
            }
            let chunk = &miss_indices[sb_start..cur];
            let chunk_imgs: Vec<&RgbImage> = chunk.iter().map(|&i| items[i].img).collect();
            let mut chunk_pos: Vec<i32> = Vec::with_capacity(sb_tokens);
            for &i in chunk {
                chunk_pos.extend_from_slice(items[i].positions);
            }
            let (out_ptr, produced) = {
                let Some(ref tower) = self.tower else {
                    bail!("Muse-Glimmer vision tower missing");
                };
                tower.encode_batch(sess, &mut self.ws, &chunk_imgs, stream)?
            };
            if produced != sb_tokens {
                bail!("MuseGlimmerVisionTower produced {produced} tokens != {sb_tokens} expected");
            }
            let d_pos = self.ensure_scatter_pos(sess, sb_tokens)?;
            d_pos.copy_from_host_slice(&chunk_pos, stream)?;
            let pos_ptr = DevicePtr::from_buf(d_pos);
            ops_vision::scatter_embed_fp16(
                out_ptr,
                pos_ptr,
                d_residual,
                sb_tokens as i32,
                num_tokens,
                text_h as i32,
                stream,
            )?;

            // Populate bounded host LRU cache for multi-turn & chunked-prefill reuse.
            if self.cache.max_entries() > 0 {
                let mut host_fp16 = vec![0u16; sb_tokens * text_h];
                ops_mem::memcpy_d2h_slice_async(&mut host_fp16, out_ptr, stream)?;
                ops_mem::stream_sync(stream)?;
                let mut nan_n = 0usize;
                let mut inf_n = 0usize;
                for &bits in &host_fp16 {
                    if (bits & 0x7C00) == 0x7C00 {
                        if (bits & 0x03FF) != 0 {
                            nan_n += 1;
                        } else {
                            inf_n += 1;
                        }
                    }
                }
                if nan_n > 0 || inf_n > 0 {
                    tracing::warn!(
                        sb_tokens,
                        text_h,
                        nan_n,
                        inf_n,
                        images = chunk_imgs.len(),
                        "MuseGlimmerVisionTower produced non-finite FP16 embeddings"
                    );
                }
                let mut elem_off = 0usize;
                for &i in chunk {
                    let elems = items[i].merged_tokens * text_h;
                    let slice = host_fp16[elem_off..elem_off + elems].to_vec();
                    self.cache
                        .insert(items[i].key, items[i].merged_tokens, text_h, slice);
                    elem_off += elems;
                }
            }
        }
        Ok(())
    }
}
