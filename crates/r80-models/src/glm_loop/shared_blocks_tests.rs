// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Two sequences with the same words that are read at the same time end up on one set of blocks: the
// second gives up its own. The fine halves in its slot stay those of its own rows. How far does that move what it
// reads next, compared with how far it is anyway from a sequence that was read in other steps?

use std::ops::Range;

use anyhow::{Result, ensure};
use r80_ops::{DevicePtr, mem as ops_mem};

use crate::ModelRunner;

use super::GlmLoopRank;
use super::bench::{BLOCK, Card, FIRST, Reference, Seq, Setup, floats, on_every_card};
use super::shape::{EXACT, LATENT, RECENT};

const CONTEXT: usize = 4096;
const READ: usize = 2048;
const NEXT: usize = 16;

struct Pair<'a> {
    card: &'a Card<'a>,
    reference: &'a Reference,
    runner: GlmLoopRank,
}

impl Pair<'_> {
    /// What the last pass leaves of a range that one step reads.
    fn read(&mut self, seq: Seq, range: Range<usize>) -> Result<Vec<f32>> {
        let (card, stream) = (self.card, self.card.sess.compute_stream());
        let rows = range.len();
        let input = self.reference.step_input(&[(seq, range)], CONTEXT);
        self.runner.prepare_step(&card.sess, &input, stream)?;
        let (comm, dims) = (card.comm.as_ref(), input.forward_dims());
        self.runner
            .forward_prepared(&card.sess, comm, dims, Some(&[]), stream)?;
        let width = self.runner.dims.hidden;
        floats(&self.runner.buf.residual, rows * width, stream)
    }

    /// The share of coarse values that differ between the rows of two sequences, in all layers.
    fn coarse_values_apart(&self, a: Seq, b: Seq, range: Range<usize>) -> Result<f64> {
        let stream = self.card.sess.compute_stream();
        let (mut apart, mut all) = (0, 0);
        let input = self
            .reference
            .step_input(&[(a, range.clone()), (b, range.clone())], CONTEXT);
        let blocks = input.max_blocks_per_seq as usize;
        for bank in &self.runner.cache.rows {
            let row = |seq: usize, at: usize| -> Result<Vec<u8>> {
                let block = input.block_table[seq * blocks + at / BLOCK] as usize;
                let first = (block * BLOCK + at % BLOCK) * LATENT;
                let from = DevicePtr::from_buf_offset(&bank.latent, first);
                ops_mem::read_device_vec(from, LATENT, stream)
            };
            for at in range.clone() {
                for (x, y) in row(0, at)?.into_iter().zip(row(1, at)?) {
                    apart += usize::from(x & 15 != y & 15) + usize::from(x >> 4 != y >> 4);
                    all += 2;
                }
            }
        }
        Ok(apart as f64 / all as f64)
    }
}

fn distance(got: &[f32], want: &[f32]) -> f64 {
    let squares = |x: &mut dyn Iterator<Item = f64>| x.map(|v| v * v).sum::<f64>();
    let apart = squares(&mut got.iter().zip(want).map(|(a, b)| f64::from(a - b)));
    (apart / squares(&mut want.iter().map(|&b| f64::from(b)))).sqrt()
}

#[test]
#[ignore = "needs GPUs, a packed reference model and its reference"]
fn a_sequence_on_the_blocks_of_another_gpu() -> Result<()> {
    let setup = Setup::from_env("ONECAT_GLM_PACK", CONTEXT, READ)?;
    let reference = Reference::open("ONECAT_GLM_REFERENCE")?;
    on_every_card(setup.tp, |card| {
        let runner = setup.load(card)?;
        let mut pair = Pair {
            card,
            reference: &reference,
            runner,
        };
        let second = Seq::new(1, CONTEXT);
        let mixed = Seq {
            slot: second.slot,
            ..FIRST
        };
        pair.read(FIRST, 0..READ)?;
        for steps in [
            vec![READ],
            vec![1024, READ],
            vec![48, READ],
            vec![READ - 96, READ],
        ] {
            let mut from = 0;
            for &to in &steps {
                pair.read(second, from..to)?;
                from = to;
            }
            let start = pair.coarse_values_apart(FIRST, second, 0..EXACT)?;
            let end = pair.coarse_values_apart(FIRST, second, READ - RECENT..READ)?;
            let next = READ..READ + NEXT;
            let first = pair.read(FIRST, next.clone())?;
            let own = pair.read(second, next.clone())?;
            let both = pair.read(mixed, next)?;
            let (steps_alone, blocks) = (distance(&own, &first), distance(&both, &own));
            card.say(&format!(
                "read up to {steps:?}: coarse values apart {:.3} % at the start, {:.3} % at the end; next rows apart \
                 {:.2} % by other steps, {:.2} % by other blocks",
                100.0 * start,
                100.0 * end,
                100.0 * steps_alone,
                100.0 * blocks,
            ));
            ensure!(
                blocks < 0.05,
                "the blocks of another sequence move the result by {blocks}"
            );
        }
        Ok(())
    })
}
