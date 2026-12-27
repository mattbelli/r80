// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — How a picture is laid out for GLM-5.4: on a black canvas of whole tokens, scaled down only if it needs
// more of them than the model takes.

use anyhow::{Result, ensure};

use crate::bicubic::scale_bicubic;
use crate::preprocess::RgbImage;

pub const GLM_PATCH: usize = 14;
/// Patches per side of the group that becomes a token.
pub const GLM_MERGE: usize = 2;
pub const GLM_MIN_IMAGE_TOKENS: usize = 16;
pub const GLM_MAX_IMAGE_TOKENS: usize = 8000;
/// Pixels per side of a token.
const TOKEN: usize = GLM_PATCH * GLM_MERGE;
pub const GLM_TOKEN_PIXELS: usize = TOKEN * TOKEN;
/// `<|image|>`, if the config does not say.
pub const GLM_IMAGE_TOKEN_ID: i32 = 154_854;

/// The canvas, and the size the picture has in its upper left corner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmCanvas {
    pub height: usize,
    pub width: usize,
    pub content_height: usize,
    pub content_width: usize,
}

fn aligned(pixels: usize) -> usize {
    pixels.next_multiple_of(TOKEN)
}

fn tokens(height: usize, width: usize) -> usize {
    (height / TOKEN) * (width / TOKEN)
}

/// The largest canvas of up to `most` tokens for a picture of this shape.
fn largest(height: usize, width: usize, most: usize) -> (usize, usize) {
    let (mut low, mut high, mut best) = (1, height, (TOKEN, TOKEN));
    while low <= high {
        let content = low.midpoint(high);
        let canvas = (aligned(content), aligned((width * content / height).max(1)));
        if tokens(canvas.0, canvas.1) <= most {
            best = canvas;
            low = content + 1;
        } else {
            high = content - 1;
        }
    }
    best
}

impl GlmCanvas {
    /// For a picture that may take up to `most` tokens. Same numbers as the model's own preparation.
    pub fn plan(height: usize, width: usize, most: usize) -> Result<Self> {
        ensure!(
            height > 0 && width > 0,
            "a picture of {width} x {height} pixels"
        );
        let most = most.clamp(GLM_MIN_IMAGE_TOKENS, GLM_MAX_IMAGE_TOKENS);
        let pixels = height as f64 * width as f64;
        let least = (GLM_MIN_IMAGE_TOKENS * GLM_TOKEN_PIXELS) as f64;
        let mut canvas = (aligned(height), aligned(width));
        if tokens(canvas.0, canvas.1) < GLM_MIN_IMAGE_TOKENS {
            let scale = (least / pixels).sqrt();
            let side = |size: usize| aligned(((size as f64 * scale).ceil() as usize).max(1));
            canvas = (side(height), side(width));
        }
        if tokens(canvas.0, canvas.1) > most {
            canvas = largest(height, width, most);
        }
        let fit = |canvas: usize, size: usize| canvas as f64 / size as f64;
        let mut scale = fit(canvas.0, height).min(fit(canvas.1, width));
        if pixels >= least {
            scale = scale.min(1.0);
        }
        let content =
            |size: usize, canvas: usize| ((size as f64 * scale).floor() as usize).clamp(1, canvas);
        Ok(Self {
            height: canvas.0,
            width: canvas.1,
            content_height: content(height, canvas.0),
            content_width: content(width, canvas.1),
        })
    }

    pub fn tokens(&self) -> usize {
        tokens(self.height, self.width)
    }

    /// Time, rows and columns of its tokens.
    pub fn grid(&self) -> [i32; 3] {
        [1, (self.height / TOKEN) as i32, (self.width / TOKEN) as i32]
    }

    pub fn draw(&self, picture: &RgbImage) -> Result<RgbImage> {
        let content = scale_bicubic(picture, self.content_height, self.content_width)?;
        if (self.content_height, self.content_width) == (self.height, self.width) {
            return Ok(content);
        }
        let (row, wide) = (self.content_width * 3, self.width * 3);
        let mut data = vec![0u8; self.height * wide];
        for (to, from) in data
            .chunks_exact_mut(wide)
            .zip(content.data.chunks_exact(row))
        {
            to[..row].copy_from_slice(from);
        }
        RgbImage::new(self.width, self.height, data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What `Glm5NextImageProcessor` makes of these sizes.
    #[test]
    fn canvases_have_the_size_the_model_expects() -> Result<()> {
        for ((width, height), (canvas_width, canvas_height), tokens) in [
            ((644, 448), (644, 448), 368),
            ((333, 1000), (336, 1008), 432),
            ((40, 30), (140, 112), 20),
            ((1920, 1080), (1932, 1092), 2691),
            ((4032, 3024), (2884, 2156), 7931),
            ((3000, 90), (3024, 112), 432),
        ] {
            let c = GlmCanvas::plan(height, width, GLM_MAX_IMAGE_TOKENS)?;
            assert_eq!((c.width, c.height), (canvas_width, canvas_height));
            assert_eq!(c.tokens(), tokens);
            // No picture is stretched, and none that fits is scaled.
            let skew = c.content_width as f64 / c.content_height as f64 * height as f64;
            assert!((skew / width as f64 - 1.0).abs() < 0.02, "{c:?}");
            if tokens > 20 && tokens < 7000 {
                assert_eq!((c.content_width, c.content_height), (width, height));
            }
        }
        // Two rows of pixels are the most that this strip can have in 100 tokens.
        assert_eq!(GlmCanvas::plan(28, 28_000, 100)?.tokens(), 72);
        assert!(GlmCanvas::plan(1080, 1920, 500)?.tokens() <= 500);
        assert!(GlmCanvas::plan(0, 5, 500).is_err());
        Ok(())
    }

    #[test]
    fn the_rest_of_a_canvas_is_black() -> Result<()> {
        let picture = RgbImage::solid(130, 100, [9, 8, 7])?;
        let canvas = GlmCanvas::plan(100, 130, GLM_MAX_IMAGE_TOKENS)?;
        let drawn = canvas.draw(&picture)?;
        assert_eq!((drawn.width, drawn.height), (140, 112));
        let pixel = |x: usize, y: usize| {
            let at = (y * drawn.width + x) * 3;
            &drawn.data[at..at + 3]
        };
        assert_eq!(
            (pixel(0, 0), pixel(129, 99)),
            (&[9, 8, 7][..], &[9, 8, 7][..])
        );
        assert_eq!(
            (pixel(130, 99), pixel(129, 100)),
            (&[0; 3][..], &[0; 3][..])
        );
        Ok(())
    }
}
