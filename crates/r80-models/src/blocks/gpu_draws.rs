// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Words drawn on the GPUs: drafter and verify rows share the noise of a text position.

use anyhow::{Result, ensure};
use r80_ops::{DeviceBuffer, DevicePtr, Event, OnecatStream, PinnedBuf, Session, device_query};

use super::lm_head_sample::NucleusBuf;

/// Sequences that draw at the same time.
pub const GPU_DRAWS_MAX: usize = 16;

const N: usize = GPU_DRAWS_MAX;
const WORDS: usize = 5 * N;
/// Verify rows per sequence at most.
const ROWS_PER_SEQ: usize = 16;

/// How one sequence draws its words. The default takes the likeliest word.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Draw {
    pub temperature: f32,
    /// Draw from the likeliest words that together hold this part of the probability.
    pub top_p: f32,
    pub seed: u64,
}

/// `[seed u64; N] [temperature f32; N] [draft temperature f32; N] [top_p f32; N]`, read by the
/// captured draft graphs.
pub struct GpuDraws {
    dev: DeviceBuffer,
    host: PinnedBuf<u32>,
    uploaded: Event,
    in_flight: bool,
    sharpness: f32,
    nucleus: NucleusBuf,
    from_nucleus: bool,
    supported: bool,
}

impl GpuDraws {
    /// A drafter less sure than its model does better when it draws from `score * sharpness /
    /// temperature`. The output does not depend on it.
    pub fn new(
        sess: &Session,
        sharpness: f32,
        tp_size: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        ensure!(
            sharpness.is_finite() && sharpness > 0.0,
            "a draft sharpness of {sharpness}"
        );
        Ok(Self {
            dev: sess.alloc_zeroed(WORDS * 4, stream)?,
            host: PinnedBuf::filled(WORDS, 0)?,
            uploaded: Event::new(sess, false)?,
            in_flight: false,
            sharpness,
            nucleus: NucleusBuf::new(sess, N * ROWS_PER_SEQ, tp_size, stream)?,
            from_nucleus: false,
            supported: device_query(sess.device_id())?.sm_major >= 8,
        })
    }

    /// SM70 has no kernels that draw words.
    pub fn supported(&self) -> bool {
        self.supported
    }

    pub fn seeds(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.dev)
    }

    pub fn temperatures(&self) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.dev, 2 * N * 4)
    }

    pub fn draft_temperatures(&self) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.dev, 3 * N * 4)
    }

    pub(super) fn top_ps(&self) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.dev, 4 * N * 4)
    }

    /// Set when a sequence draws from less than the whole vocabulary.
    pub(super) fn nucleus(&self) -> Option<&NucleusBuf> {
        self.from_nucleus.then_some(&self.nucleus)
    }

    /// Uploads only when a value changes, which is once or twice per request.
    pub fn set(&mut self, draws: &[Draw], stream: OnecatStream) -> Result<()> {
        let words = pack(draws, self.sharpness)?;
        self.from_nucleus = draws.iter().any(|d| d.temperature > 0.0 && d.top_p < 1.0);
        if self.host.as_slice() == words {
            return Ok(());
        }
        if self.in_flight {
            self.uploaded.sync()?;
        }
        self.host.copy_from_slice(&words);
        self.dev
            .copy_from_host_slice(self.host.as_slice(), stream)?;
        self.uploaded.record(stream)?;
        self.in_flight = true;
        Ok(())
    }
}

fn pack(draws: &[Draw], sharpness: f32) -> Result<[u32; WORDS]> {
    ensure!(
        draws.len() <= N,
        "GPU draws for {} sequences, at most {N}",
        draws.len()
    );
    let mut words = [0u32; WORDS];
    for (s, d) in draws.iter().enumerate() {
        words[2 * s] = d.seed as u32;
        words[2 * s + 1] = (d.seed >> 32) as u32;
        words[2 * N + s] = d.temperature.to_bits();
        words[3 * N + s] = (d.temperature / sharpness).to_bits();
        words[4 * N + s] = d.top_p.to_bits();
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeds_come_first_and_unused_rows_stay_greedy() {
        let one = Draw {
            temperature: 1.0,
            top_p: 0.95,
            seed: 0x1111_2222_3333_4444,
        };
        let greedy = Draw {
            seed: 7,
            ..Draw::default()
        };
        let words = pack(&[one, greedy], 1.5).unwrap();
        assert_eq!(words[..4], [0x3333_4444, 0x1111_2222, 7, 0]);
        assert_eq!(f32::from_bits(words[2 * N]), 1.0);
        assert_eq!(f32::from_bits(words[3 * N]), 1.0 / 1.5);
        assert_eq!(f32::from_bits(words[4 * N]), 0.95);
        let set = words[2 * N..].iter().filter(|&&w| w != 0).count();
        assert_eq!(set, 3);
        assert!(pack(&[one; N + 1], 1.0).is_err());
    }
}
