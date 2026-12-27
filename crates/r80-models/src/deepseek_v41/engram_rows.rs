// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — DeepSeek-V4.1 Engram: which table rows a text asks for.

use super::engram_host::SharedEngramHost;
use super::types::DSV41_ENGRAM_HEADS;

impl SharedEngramHost {
    pub(super) fn compress(&self, token: i32) -> i64 {
        usize::try_from(token)
            .ok()
            .and_then(|t| self.token_map.get(t))
            .map_or(self.pad_compressed, |&c| i64::from(c))
    }

    /// Table rows of the compressed tokens `comp` behind the three tokens `hist`.
    pub(super) fn hash_rows(&self, hist: &[i64; 3], comp: &[i64], row_ids: &mut [u64]) {
        let (heads, _) = row_ids.as_chunks_mut::<DSV41_ENGRAM_HEADS>();
        for (i, ids) in heads.iter_mut().enumerate() {
            let mut blocked = false;
            let prods: [i64; 4] = std::array::from_fn(|lag| {
                let cur = if lag <= i {
                    comp[i - lag]
                } else {
                    hist[3 + i - lag]
                };
                blocked |= cur == -1;
                let eff = if blocked { self.pad_compressed } else { cur };
                eff.wrapping_mul(self.multipliers[lag])
            });
            for (h, id) in ids.iter_mut().enumerate() {
                let mut val = prods[0] ^ prods[1];
                if h >= 8 {
                    val ^= prods[2];
                }
                if h >= 16 {
                    val ^= prods[3];
                }
                *id = (val.rem_euclid(self.primes[h]) + self.offsets[h]) as u64;
            }
        }
    }

    /// Rows for `StepInput::engram_lookahead`.
    pub(super) fn rows_ahead(&self, tokens: &[i32]) -> Vec<u64> {
        let comp: Vec<i64> = tokens.iter().map(|&t| self.compress(t)).collect();
        let Some((hist, next)) = comp.split_first_chunk::<3>() else {
            return Vec::new();
        };
        let mut row_ids = vec![0u64; next.len() * DSV41_ENGRAM_HEADS];
        self.hash_rows(hist, next, &mut row_ids);
        row_ids
    }
}

#[cfg(test)]
mod tests {
    use super::super::engram_host::tests::{make_single_token_step, make_synthetic_host};
    use super::*;

    #[test]
    fn rows_ahead_are_the_rows_the_next_chunk_asks_for() {
        let (host, _guard) = make_synthetic_host("ahead");
        let text = [4, 9, 13, 5, -1, 7, 40, 8];
        let hash = |hist: [i64; 3], tokens: &[i32]| {
            let comp: Vec<i64> = tokens.iter().map(|&t| host.compress(t)).collect();
            let mut ids = vec![0u64; tokens.len() * DSV41_ENGRAM_HEADS];
            host.hash_rows(&hist, &comp, &mut ids);
            ids
        };
        let whole = hash([-1; 3], &text);
        assert_eq!(host.rows_ahead(&text), whole[3 * DSV41_ENGRAM_HEADS..]);
        assert!(host.rows_ahead(&text[..3]).is_empty());

        // The first word of a text sees only padding behind it.
        let pad = host.pad_compressed;
        let val = 4i64 ^ (pad * 3);
        assert_eq!(whole[0], val.rem_euclid(31) as u64);
        assert_eq!(
            whole[23],
            (val ^ (pad * 5) ^ (pad * 7)).rem_euclid(31) as u64
        );

        let mut step = make_single_token_step(4, 0, 0);
        step.engram_lookahead = text.to_vec();
        host.start_fetch_for_step(0, 1, &step, 1, false).unwrap();
        let cache = host.ram_cache.lock().unwrap();
        for &id in &whole[3 * DSV41_ENGRAM_HEADS..] {
            if let Some(row) = cache.get(id) {
                assert_eq!(row[..8], id.to_le_bytes());
            }
        }
        assert!(cache.get(whole[7 * DSV41_ENGRAM_HEADS]).is_some());
    }
}
