// SPDX-License-Identifier: Apache-2.0
// r80 — DeepSeek-V4.1's output head: found in the pack, copied to 8 and 4 bits, and its FP16 rows given up.

use anyhow::{Result, bail};
use r80_ops::mem::stream_sync;
use r80_ops::{DevicePtr, OnecatStream, Session};
use r80_plan::SM70ExecutionPlan;
use r80_weights::{SpareRoom, WeightArena};

use crate::blocks::{LmHeadConfig, LmHeadWeight, UnifiedLmHead};

const NAME: &str = "lm_head.weight";

pub(super) struct HeadShape {
    pub(super) rank: usize,
    pub(super) vocab_size: i32,
    pub(super) unpadded_vocab_size: i32,
    pub(super) hidden_size: i32,
    pub(super) max_verify_tokens: usize,
    pub(super) max_batch: usize,
}

/// The words this card scores: how many, the first one, and whether the cards share the vocabulary.
fn share(rows: i32, vocab_size: i32, tp_size: usize, rank: usize) -> Result<(i32, i32, bool)> {
    if rows == vocab_size {
        Ok((vocab_size, 0, false))
    } else if rows > 0 && rows * (tp_size as i32) == vocab_size {
        Ok((rows, (rank as i32) * rows, true))
    } else {
        bail!("unexpected {NAME} dim0={rows} for vocab_size={vocab_size} tp={tp_size}")
    }
}

/// The head of this card, inactive on a stage without one, and the room its FP16 rows leave behind.
///
/// Without FP16 rows the 8-bit copy also decides at temperature 0. It has always done so on the card with the padded
/// end of the vocabulary, and everywhere for draws. `ONECAT_DSV41_FP16_HEAD=1` keeps the rows.
pub(super) fn build_head(
    sess: &Session,
    arena: &mut WeightArena,
    plan: &SM70ExecutionPlan,
    shape: &HeadShape,
    stream: OnecatStream,
) -> Result<(UnifiedLmHead, SpareRoom)> {
    let tp_size = plan.tp_size.max(1);
    let (weight, (vocab_local, vocab_offset, sharded)) = match arena.get_opt(NAME) {
        Some((meta, rows)) => {
            let vocab_size = shape.vocab_size;
            let n = meta.shape.first().map_or(vocab_size, |&n| n as i32);
            let weight = LmHeadWeight::RawFp16(DevicePtr::from_raw(rows));
            (weight, share(n, vocab_size, tp_size, shape.rank)?)
        }
        None => (LmHeadWeight::Inactive, (0, 0, false)),
    };
    let active = weight.is_active();
    let mut head = UnifiedLmHead::new(
        sess,
        LmHeadConfig {
            rank: shape.rank,
            tp_size,
            vocab_size: shape.vocab_size,
            hidden_size: shape.hidden_size,
            vocab_local,
            vocab_offset,
            sharded,
            max_logit_rows: shape.max_verify_tokens,
            max_full_logit_rows: shape.max_batch,
            max_last_hidden_rows: shape.max_verify_tokens,
            alloc_packed_argmax: false,
            alloc_verify_tokens: if active {
                shape.max_verify_tokens.max(64)
            } else {
                0
            },
            lm_head_policy: plan.accel.lm_head.policy,
            top1_policy: plan.accel.lm_head_top1.policy,
            weight,
        },
        stream,
    )?
    .with_unpadded_vocab_size(shape.unpadded_vocab_size);
    if active {
        if head.init_sm8_int8_head(sess, stream)? {
            head.init_qpn4_draft_head(sess, stream)?;
        } else {
            head.init_qpn8_qpn4_heads(sess, true, stream)?;
        }
    }
    let keep = std::env::var("ONECAT_DSV41_FP16_HEAD").is_ok_and(|v| v == "1");
    if keep || !head.give_up_fp16() {
        return Ok((head, SpareRoom::default()));
    }
    // The copies are made from the rows: only when that is done may others write there.
    stream_sync(stream)?;
    Ok((head, SpareRoom::new(arena.give_away(NAME)?)))
}

#[cfg(test)]
mod tests {
    use super::share;

    #[test]
    fn three_cards_share_the_padded_vocabulary() {
        let parts = [0, 1, 2].map(|rank| share(43_136, 129_408, 3, rank).unwrap());
        assert_eq!(
            parts,
            [0, 43_136, 86_272].map(|first| (43_136, first, true))
        );
        assert_eq!(share(129_408, 129_408, 3, 2).unwrap(), (129_408, 0, false));
        assert!(share(43_000, 129_408, 3, 0).is_err());
    }
}
