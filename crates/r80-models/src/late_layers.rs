// SPDX-License-Identifier: Apache-2.0
// r80 — Layers at the end of a model that remember nothing but a short window.
//
// Later tokens read what such a layer computed for a token only within its window. While a long prompt is read, most
// chunks can therefore stop before these layers: nobody ever looks at what they would have left behind. Only the tokens
// close in front of a boundary, where an answer begins or a state is kept, have to go all the way.
//
// This is exact, not an approximation. `reach` counts how far back the windows of the remaining layers add up.

/// The last layers of a model, when they keep only a window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LateLayers {
    /// The first of them. All layers before it write state that any later token may read.
    pub first: usize,
    /// Number of layers of the model.
    pub end: usize,
    /// Tokens that one token sees in such a layer, itself included.
    pub window: usize,
    /// Tokens in front of a boundary for which something else, such as a drafter, reads the input of these layers.
    pub kept: usize,
}

impl LateLayers {
    /// How many tokens in front of a boundary have to pass through `layer` so that everything behind it is exact.
    #[inline]
    pub fn reach(&self, layer: usize) -> usize {
        self.kept.max(self.window) + (self.end - 1).saturating_sub(layer) * self.window
    }

    /// The layer before which a chunk can stop that ends `distance` tokens in front of the next boundary. None: it has
    /// to go through all of them.
    #[inline]
    pub fn stop(&self, distance: usize) -> Option<usize> {
        (self.first..self.end).find(|&layer| self.reach(layer) <= distance)
    }
}

#[cfg(test)]
mod tests {
    use super::LateLayers;

    const LATE: LateLayers = LateLayers {
        first: 21,
        end: 40,
        window: 128,
        kept: 256,
    };

    #[test]
    fn chunks_stop_later_the_closer_they_are_to_the_boundary() {
        assert_eq!(LATE.stop(1_000_000), Some(21));
        assert_eq!(LATE.stop(2_560), Some(21));
        assert_eq!(LATE.stop(2_559), Some(22));
        assert_eq!(LATE.stop(2_048), Some(25));
        assert_eq!(LATE.stop(256), Some(39));
        assert_eq!(LATE.stop(255), None);
        assert_eq!(LATE.stop(0), None);
    }

    /// Follows which rows are exact through the layers, for chunks that stop as late as they have to.
    #[test]
    fn windows_never_reach_behind_a_chunk_that_stopped() {
        for boundary in [256usize, 300, 2_559, 2_560, 2_561, 5_000] {
            for chunk in [16usize, 100, 512, 2_048] {
                // For every late layer the first row from which on its input was exact and it ran.
                let mut from = vec![0usize; LATE.end];
                let mut start = 0;
                while start < boundary {
                    let end = boundary.min(start + chunk);
                    let stop = LATE.stop(boundary - end).unwrap_or(LATE.end);
                    let mut exact = start;
                    for (layer, from) in from.iter_mut().enumerate().skip(LATE.first) {
                        if layer >= stop {
                            *from = end;
                        } else if exact > start {
                            *from = exact;
                        }
                        // A row is exact when its whole window is.
                        if *from > 0 {
                            exact = end.min(start.max(*from + LATE.window - 1));
                        }
                    }
                    start = end;
                }
                for (layer, &from) in from.iter().enumerate().skip(LATE.first) {
                    assert!(
                        from == 0 || from + LATE.kept <= boundary,
                        "layer {layer} is exact from {from} on, boundary {boundary}, chunk {chunk}"
                    );
                }
            }
        }
    }
}
