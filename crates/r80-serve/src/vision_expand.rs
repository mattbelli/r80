// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Pure multimodal placeholder splitting, content-hash salting,
// DeepSeek-V4.1 / Qwen-VL / SigLIP grid planning, and span expansion helpers (0 unsafe).

use std::sync::Arc;

use anyhow::{Context, Result};
use r80_engine::VisionImageInput;
use r80_vision::deepseek_vit::plan_deepseek_v41_grid;
use r80_vision::{
    GLM_TOKEN_PIXELS, GlmCanvas, MUSE_GLIMMER_DEFAULT_MAX_IMAGE_TOKENS,
    PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID, PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID,
    PIXTRAL_DEFAULT_MAX_IMAGE_EDGE, RgbImage, VisionArch, VisionModelMetadata, fnv1a_64_image,
    plan_muse_glimmer_grid, plan_pixtral_grid, resize_rgb_bicubic, resize_rgb_bilinear,
    resize_rgb_lanczos, smart_resize_grid,
};

use super::{AUDIO_PLACEHOLDER, VIDEO_PLACEHOLDER, VISION_PLACEHOLDER};

pub(super) fn split_media_placeholders(text: &str) -> Vec<&str> {
    let mut segments = Vec::new();
    let mut rest = text;
    loop {
        let next = [VISION_PLACEHOLDER, VIDEO_PLACEHOLDER, AUDIO_PLACEHOLDER]
            .into_iter()
            .filter_map(|ph| rest.find(ph).map(|pos| (pos, ph.len())))
            .min_by_key(|&(pos, _)| pos);
        match next {
            Some((pos, len)) => {
                segments.push(&rest[..pos]);
                rest = &rest[pos + len..];
            }
            None => {
                segments.push(rest);
                return segments;
            }
        }
    }
}

pub(super) fn hash_video_frames(frames: &[RgbImage]) -> u64 {
    let mut acc = 0xcbf2_9ce4_8422_2325u64 ^ (frames.len() as u64);
    for frame in frames {
        acc ^= fnv1a_64_image(frame);
        acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
    }
    acc
}

fn salt_content_hash(base_hash: u64, width: usize, height: usize, grid_thw: [i32; 3]) -> u64 {
    const PRIME: u64 = 1_099_511_628_211;
    let mut h = base_hash;
    for v in [
        width as u64,
        height as u64,
        grid_thw[0] as u64,
        grid_thw[1] as u64,
        grid_thw[2] as u64,
    ] {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(PRIME);
        }
    }
    h
}

fn resize_if_needed(img: RgbImage, h: usize, w: usize) -> Result<RgbImage> {
    if img.height == h && img.width == w {
        Ok(img)
    } else {
        resize_rgb_bilinear(&img, h, w)
    }
}

fn push_pixtral_grid_span(
    tokens: &mut Vec<i32>,
    meta: &VisionModelMetadata,
    merged_h: usize,
    merged_w: usize,
) -> usize {
    let offset = tokens.len();
    let img_tok = meta.image_token_id;
    let brk_tok = if meta.image_break_token_id >= 0 {
        meta.image_break_token_id
    } else {
        PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID
    };
    let end_tok = if meta.vision_end_token_id >= 0 {
        meta.vision_end_token_id
    } else {
        PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID
    };
    tokens.reserve(merged_h * (merged_w + 1));
    for r in 0..merged_h {
        tokens.resize(tokens.len() + merged_w, img_tok);
        tokens.push(if r + 1 == merged_h { end_tok } else { brk_tok });
    }
    offset
}

fn push_vision_span(tokens: &mut Vec<i32>, meta: &VisionModelMetadata, count: usize) -> usize {
    if meta.vision_start_token_id >= 0 {
        tokens.push(meta.vision_start_token_id);
    }
    let offset = tokens.len();
    tokens.resize(offset + count, meta.image_token_id);
    if meta.vision_end_token_id >= 0 {
        tokens.push(meta.vision_end_token_id);
    }
    offset
}

pub(super) fn expand_single_media_item(
    is_video: bool,
    mut frames: Vec<RgbImage>,
    eff: &VisionModelMetadata,
    base_hash: u64,
    prompt_tokens: &mut Vec<i32>,
) -> Result<(VisionImageInput, usize, [i32; 3])> {
    let first = frames
        .first()
        .context("video media item contains zero frames")?;
    if !is_video && eff.image_token_id == r80_vision::INKLING2_IMAGE_TOKEN_ID {
        let tile = r80_vision::INKLING2_TILE_SIZE;
        let max_toks = (eff.max_pixels / (tile * tile)).max(1);
        let (prepped, gthw, n_tok) = r80_vision::prepare_inkling2_image(first, max_toks)?;
        let chash = salt_content_hash(base_hash, prepped.width, prepped.height, gthw);
        let toff = push_vision_span(prompt_tokens, eff, n_tok);
        let mut v = VisionImageInput::new(prepped, chash, toff, n_tok);
        v.grid_thw = Some(gthw);
        return Ok((v, toff, gthw));
    }
    if eff.arch == VisionArch::GlmLoop {
        anyhow::ensure!(
            !is_video,
            "this model reads no videos: send their frames as images"
        );
        let canvas = GlmCanvas::plan(first.height, first.width, eff.max_pixels / GLM_TOKEN_PIXELS)?;
        let (gthw, n_tok) = (canvas.grid(), canvas.tokens());
        let chash = salt_content_hash(base_hash, canvas.width, canvas.height, gthw);
        let toff = push_vision_span(prompt_tokens, eff, n_tok);
        let mut v = VisionImageInput::new(canvas.draw(first)?, chash, toff, n_tok);
        v.grid_thw = Some(gthw);
        return Ok((v, toff, gthw));
    }
    if !is_video && eff.arch == VisionArch::MuseGlimmer {
        let cell = eff.patch_size.saturating_mul(eff.merge_size).max(1);
        let cell_px = cell.saturating_mul(cell);
        let max_toks = if eff.max_pixels > 0 {
            (eff.max_pixels / cell_px).max(1)
        } else if eff.max_image_tokens > 0 {
            eff.max_image_tokens
        } else {
            MUSE_GLIMMER_DEFAULT_MAX_IMAGE_TOKENS
        };
        let mg = plan_muse_glimmer_grid(
            first.height,
            first.width,
            eff.patch_size,
            eff.merge_size,
            max_toks,
        )?;
        let gthw = [1i32, mg.merged_h as i32, mg.merged_w as i32];
        let n_tok = mg.num_merged_tokens();
        let chash = salt_content_hash(base_hash, mg.width, mg.height, gthw);
        let toff = push_vision_span(prompt_tokens, eff, n_tok);
        let resized = resize_rgb_lanczos(&frames.remove(0), mg.height, mg.width)?;
        let mut v = VisionImageInput::new(resized, chash, toff, n_tok);
        v.grid_thw = Some(gthw);
        return Ok((v, toff, gthw));
    }
    if !is_video && eff.arch == VisionArch::MistralPixtral {
        let max_edge = if eff.max_image_edge > 0 {
            eff.max_image_edge
        } else {
            PIXTRAL_DEFAULT_MAX_IMAGE_EDGE
        };
        let default_cap = max_edge.saturating_mul(max_edge);
        let max_px_override =
            (eff.max_pixels > 0 && eff.max_pixels < default_cap).then_some(eff.max_pixels);
        let pg = plan_pixtral_grid(
            first.height,
            first.width,
            eff.patch_size,
            eff.merge_size,
            max_edge,
            max_px_override,
        )?;
        let gthw = [1i32, pg.merged_h as i32, pg.merged_w as i32];
        let chash = salt_content_hash(base_hash, pg.width, pg.height, gthw);
        let n_prompt = pg.num_prompt_tokens();
        let toff = push_pixtral_grid_span(prompt_tokens, eff, pg.merged_h, pg.merged_w);
        let resized = resize_rgb_bicubic(&frames.remove(0), pg.height, pg.width)?;
        let mut v = VisionImageInput::new(resized, chash, toff, n_prompt);
        v.grid_thw = Some(gthw);
        return Ok((v, toff, gthw));
    }
    if !is_video && eff.arch == VisionArch::DeepSeekVl {
        let dg = plan_deepseek_v41_grid(
            first.width,
            first.height,
            eff.patch_size,
            eff.merge_size,
            eff.min_pixels,
            eff.max_image_tokens.max(1024),
            None,
        )?;
        let gthw = [1i32, dg.n_llm_h as i32, dg.n_llm_w as i32];
        let chash = salt_content_hash(base_hash, dg.best_width, dg.best_height, gthw);
        let toff = push_vision_span(prompt_tokens, eff, dg.num_tokens);
        let mut v = VisionImageInput::new(frames.remove(0), chash, toff, dg.num_tokens);
        v.grid_thw = Some(gthw);
        return Ok((v, toff, gthw));
    }
    let g = smart_resize_grid(
        first.height,
        first.width,
        eff.patch_size,
        eff.merge_size,
        eff.min_pixels,
        eff.max_pixels,
    )?;
    let grid_t = if is_video {
        frames.len().div_ceil(eff.temporal_patch_size.max(1))
    } else {
        1
    };
    let n_tok = grid_t
        .checked_mul(g.num_merged_tokens())
        .context("vision token count overflow")?;
    if eff.arch == VisionArch::QwenVl {
        check_vit_item(n_tok)?;
    }
    let gthw = [grid_t as i32, g.merged_h as i32, g.merged_w as i32];
    let chash = salt_content_hash(base_hash, g.width, g.height, gthw);
    let toff = push_vision_span(prompt_tokens, eff, n_tok);
    let entry = if is_video {
        let resized = frames
            .into_iter()
            .map(|f| Ok(Arc::new(resize_if_needed(f, g.height, g.width)?)))
            .collect::<Result<Vec<_>>>()?;
        VisionImageInput::new_video(resized, gthw, chash, toff, n_tok)?
    } else {
        let mut v = VisionImageInput::new(
            resize_if_needed(frames.remove(0), g.height, g.width)?,
            chash,
            toff,
            n_tok,
        );
        v.grid_thw = Some(gthw);
        v
    };
    Ok((entry, toff, gthw))
}

fn check_vit_item(tokens: usize) -> Result<()> {
    use r80_vision::MAX_VIT_SUBBATCH_MERGED_TOKENS as LIMIT;
    anyhow::ensure!(
        tokens <= LIMIT,
        "single vision item requires {tokens} merged tokens (limit {LIMIT}); reduce max_pixels or send fewer video frames"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_item_must_fit_one_vision_subbatch() {
        for tokens in [1, 1279, 1280] {
            check_vit_item(tokens).unwrap();
        }
        for tokens in [1281, 4096, 33 * 256, 16384] {
            let err = check_vit_item(tokens).unwrap_err().to_string();
            assert!(err.contains("max_pixels") && err.contains("frames"));
        }
    }

    #[test]
    fn video_container_is_not_an_encoded_frame() {
        for url in [
            "data:video/mp4;base64,AQID",
            "https://example.org/v.MP4?x=1",
        ] {
            let part = serde_json::json!({"video_url":{"url":url}});
            let error = crate::media_parse::try_parse_video_part(&part, 0).unwrap_err();
            assert!(error.contains("frames"));
        }
    }

    #[test]
    fn glm_pictures_become_a_grid_of_tokens() -> Result<()> {
        let config = serde_json::json!({
            "architectures": ["GlmLoopForConditionalGeneration"], "model_type": "glm_loop",
            "image_token_id": 154_854, "image_start_token_id": 154_830, "image_end_token_id": 154_831,
            "vision_config": {"model_type": "glm_loop_vision", "patch_size": 14, "spatial_merge_size": 2,
                              "temporal_patch_size": 2},
        });
        let dir = std::env::temp_dir().join(format!("glm_meta_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("config.json"), config.to_string())?;
        let meta = VisionModelMetadata::from_model_dirs(&dir, &dir);
        std::fs::remove_dir_all(&dir)?;
        assert!(meta.arch == VisionArch::GlmLoop && meta.max_image_tokens == 8000);

        let picture = || RgbImage::solid(1920, 1080, [9, 9, 9]);
        let mut tokens = vec![7];
        let (item, offset, grid) =
            expand_single_media_item(false, vec![picture()?], &meta, 5, &mut tokens)?;
        assert_eq!((grid, offset), ([1, 39, 69], 2));
        assert_eq!(tokens.len(), 1 + 2 + 39 * 69);
        assert_eq!((tokens[1], tokens[tokens.len() - 1]), (154_830, 154_831));
        assert!(tokens[2..tokens.len() - 1].iter().all(|&t| t == 154_854));
        assert_eq!((item.image.width, item.image.height), (1932, 1092));
        // A request may ask for less.
        let small = VisionModelMetadata {
            max_pixels: 300 * GLM_TOKEN_PIXELS,
            ..meta
        };
        let (item, _, _) =
            expand_single_media_item(false, vec![picture()?], &small, 5, &mut tokens)?;
        assert!((200..=300).contains(&item.num_vision_tokens));
        let film = vec![picture()?, picture()?];
        assert!(expand_single_media_item(true, film, &meta, 5, &mut tokens).is_err());
        Ok(())
    }

    #[test]
    fn muse_glimmer_non_square_image_expands_image_start_patches_end() {
        let meta = VisionModelMetadata {
            arch: VisionArch::MuseGlimmer,
            patch_size: 14,
            temporal_patch_size: 2,
            merge_size: 2,
            vision_start_token_id: r80_vision::MUSE_GLIMMER_IMAGE_START_TOKEN_ID,
            vision_end_token_id: r80_vision::MUSE_GLIMMER_IMAGE_END_TOKEN_ID,
            image_token_id: r80_vision::MUSE_GLIMMER_IMAGE_TOKEN_ID,
            image_break_token_id: -1,
            min_pixels: 28 * 28,
            max_pixels: 4096 * 28 * 28,
            max_image_tokens: 4096,
            max_image_edge: 0,
        };
        let img = RgbImage::new(672, 336, vec![128u8; 672 * 336 * 3]).unwrap();
        let mut tokens = vec![10i32, 20i32];
        let (vi, toff, gthw) =
            expand_single_media_item(false, vec![img], &meta, 0x1234, &mut tokens).unwrap();
        assert_eq!(gthw, [1, 12, 24]);
        assert_eq!(toff, 3); // [10, 20, 200080, 200092 x 288, 200081]
        assert_eq!(tokens.len(), 2 + 1 + 288 + 1);
        assert_eq!(tokens[2], 200_080);
        assert!(tokens[3..291].iter().all(|&t| t == 200_092));
        assert_eq!(tokens[291], 200_081);
        assert_eq!(vi.token_offset, 3);
        assert_eq!(vi.num_vision_tokens, 288);
        assert_eq!((vi.image.width, vi.image.height), (672, 336));
    }
}
