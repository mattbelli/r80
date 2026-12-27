// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — GLM-5.4: the dense matrices, for short steps in FP16 and for long ones in whole numbers.
//
// Up to about a hundred rows a step waits for the card's memory, beyond that for its tensor cores, and those multiply
// INT8 twice as fast as FP16. The inputs of long steps are rounded for that, by far less than the experts are.

use anyhow::Result;
use r80_ops::{Fp8Tiles, Fp8TilesLaunch, Session, WholeNumbers};

use super::GlmLoopRank;
use super::forward::Step;
use super::weights::{FfnWeights, GlmLayer};

/// Steps of up to this many rows multiply in FP16: unpacking the matrices would take longer than whole numbers save.
const FP16_ROWS: usize = 160;

/// Columns of an input with one unit. Where a few columns are much louder than the others, as in the residual stream,
/// smaller groups keep the others exact.
#[derive(Debug, Clone, Copy)]
pub(super) struct Columns(i32);

/// The residual stream in front of attention.
pub(super) const STREAM: Columns = Columns(128);
/// Low-rank queries, values, and the residual stream in front of the experts.
pub(super) const EVEN: Columns = Columns(512);
/// The products of the shared expert.
pub(super) const PRODUCTS: Columns = Columns(64);

impl GlmLoopRank {
    /// Multiplies the inputs of a launch with their matrices.
    pub(super) fn multiply(
        &self,
        launch: &Fp8TilesLaunch,
        columns: Columns,
        step: &Step<'_>,
    ) -> Result<()> {
        match &self.whole_numbers {
            Some(room) if step.rows() > FP16_ROWS => {
                launch.run_in_int8(room, columns.0, step.stream)
            }
            _ => launch.run(step.stream),
        }
    }

    /// A block of the model begins: the matrices of the one before are not needed again.
    pub(super) fn begin_block(&self) {
        if let Some(room) = &self.whole_numbers {
            room.clear();
        }
    }
}

/// The dense matrices of a layer in the order of their use, those of attention and the others.
fn blocks(layer: &GlmLayer) -> [Vec<(&Fp8Tiles, Columns)>; 2] {
    let mut attention = vec![
        (&layer.wkv, STREAM),
        (&layer.wq_a, STREAM),
        (&layer.wq_b, EVEN),
        (&layer.wo, EVEN),
    ];
    if let Some(index) = &layer.index {
        attention.extend([
            (&index.wk, STREAM),
            (&index.head_weights, STREAM),
            (&index.wq_b, EVEN),
        ]);
    }
    let feed_forward = match &layer.ffn {
        FfnWeights::Moe(moe) => vec![
            (&moe.shared.gate_up, EVEN),
            (&moe.router, EVEN),
            (&moe.shared.down, PRODUCTS),
        ],
        FfnWeights::Dense(dense) => vec![(&dense.gate_up, EVEN), (&dense.down, PRODUCTS)],
    };
    [attention, feed_forward]
}

/// Room for the six-bit matrices of the largest block and the longest input of up to `rows` rows. The router and the
/// matrices of the index search have eight bits and stay with FP16. `None` if this card is not made for whole numbers, or
/// if no step is long enough.
pub(super) fn room(
    sess: &Session,
    layers: &[GlmLayer],
    rows: usize,
) -> Result<Option<WholeNumbers>> {
    let mut most = [0; 2];
    for block in layers.iter().flat_map(blocks) {
        let mut matrices = 0;
        for (matrix, columns) in block {
            let Some([bytes, input]) = WholeNumbers::bytes(matrix, i32::try_from(rows)?, columns.0)
            else {
                continue;
            };
            matrices += bytes.next_multiple_of(256);
            most[1] = most[1].max(input);
        }
        most[0] = most[0].max(matrices);
    }
    if rows <= FP16_ROWS || most[0] == 0 {
        return Ok(None);
    }
    WholeNumbers::new(sess, most).map(Some)
}
