// SPDX-License-Identifier: Apache-2.0
// r80 — Room inside the weights on the card that is free again once a weight is not needed any more.
//
// All weights of a card are one allocation, so a single one cannot be freed. Its bytes can hold other buffers instead,
// which then need no memory of their own.

use std::sync::Arc;

use anyhow::{Context, Result};
use r80_ops::mem::memset_async;
use r80_ops::{DeviceBuffer, DeviceMutPtr, OnecatStream, Session};

use crate::WeightArena;

/// Buffers start at multiples of this, like the weights.
const ALIGN: usize = 256;

impl WeightArena {
    /// Gives the bytes of a weight away. It cannot be found afterwards. The caller makes sure that no kernel reads it
    /// any more.
    pub fn give_away(&mut self, name: &str) -> Result<DeviceBuffer> {
        let meta = self
            .tensors
            .remove(name)
            .with_context(|| format!("missing tensor '{name}' in .1cw WeightArena"))?;
        let (offset, nbytes) = (meta.offset as usize, meta.nbytes as usize);
        Ok(DeviceBuffer::part_of(&self.arena, offset, nbytes)?)
    }
}

/// Where the next `nbytes` go in a room of `len` bytes, or `None` when they do not fit any more.
fn place(used: &mut usize, len: usize, nbytes: usize) -> Option<usize> {
    let at = used.next_multiple_of(ALIGN);
    let end = at.checked_add(nbytes).filter(|&end| end <= len)?;
    (nbytes > 0).then(|| {
        *used = end;
        at
    })
}

/// Places buffers in given-away bytes as long as they fit, and allocates the others as usual.
#[derive(Default)]
pub struct SpareRoom {
    whole: Option<Arc<DeviceBuffer>>,
    used: usize,
}

impl SpareRoom {
    pub fn new(whole: DeviceBuffer) -> Self {
        Self {
            whole: Some(Arc::new(whole)),
            used: 0,
        }
    }

    /// Bytes that buffers have taken so far.
    pub fn used(&self) -> usize {
        self.used
    }

    #[track_caller]
    pub fn alloc_buffer(&mut self, sess: &Session, nbytes: usize) -> Result<DeviceBuffer> {
        if let Some(whole) = &self.whole
            && let Some(at) = place(&mut self.used, whole.len(), nbytes)
        {
            return Ok(DeviceBuffer::part_of(whole, at, nbytes)?);
        }
        Ok(sess.alloc_buffer(nbytes)?)
    }

    #[track_caller]
    pub fn alloc_zeroed(
        &mut self,
        sess: &Session,
        nbytes: usize,
        stream: OnecatStream,
    ) -> Result<DeviceBuffer> {
        let buf = self.alloc_buffer(sess, nbytes)?;
        if nbytes > 0 {
            memset_async(DeviceMutPtr::from_buf(&buf), 0, nbytes, stream)?;
        }
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::place;

    #[test]
    fn buffers_follow_each_other_until_the_room_is_full() {
        // DeepSeek-V4.1 on 3 cards: two RoPE caches for 700,000 tokens, then window rings of 21 slots.
        let (len, rope, ring) = (43_136 * 5_120 * 2, 700_000 * 256, 21 * 144 * 1_024);
        let mut used = 0;
        assert_eq!(place(&mut used, len, rope), Some(0));
        assert_eq!(place(&mut used, len, rope), Some(rope));
        let rings = std::iter::from_fn(|| place(&mut used, len, ring)).count();
        assert_eq!((rings, len - used), (26, 2_801_664));
        // What does not fit takes nothing away from a smaller one behind it.
        assert_eq!(place(&mut used, len, 2_801_665), None);
        assert_eq!(place(&mut used, len, 100), Some(len - 2_801_664));
        assert_eq!(place(&mut used, len, 1), Some(len - 2_801_664 + 256));
        assert_eq!(place(&mut used, len, 0), None);
        assert_eq!(place(&mut used, len, usize::MAX), None);
    }
}
