// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Pure-Rust deterministic DeepSeek-V4.1 (1214) Engram hash-table generator.
//
// Matches official `inference/engram.py` bit-for-bit:
//   - `model.engram_token_map`  [vocab_size] I32 via HF `tokenizers` normalizer sequence
//   - `model.engram_primes`     [n_layers, (max_ngram-1)*n_heads] I64 sequential unseen primes
//   - `model.engram_offsets`    [n_layers, (max_ngram-1)*n_heads] I64 per-layer prefix sums
//   - `model.engram_multipliers`[n_layers, max_ngram] I64 via exact NumPy SeedSequence + PCG64

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use tokenizers::normalizers::replace::ReplacePattern;
use tokenizers::normalizers::{Lowercase, NFD, NFKC, Replace, Sequence, Strip, StripAccents};
use tokenizers::{NormalizedString, Normalizer, Tokenizer};

/// Synthesized `engram_hash.safetensors` payload matching the V2 `engram_host.rs` contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SynthesizedEngramHash {
    pub(crate) token_map: Vec<i32>,
    pub(crate) primes: Vec<i64>,
    pub(crate) offsets: Vec<i64>,
    pub(crate) multipliers: Vec<i64>,
    pub(crate) compressed_vocab_size: usize,
    pub(crate) num_layers: usize,
    pub(crate) heads_per_layer: usize,
    pub(crate) max_ngram_size: usize,
}

struct EngramHashConfig {
    engram_vocab_size: u64,
    max_ngram_size: usize,
    n_heads: usize,
    expected_compressed_vocab: Option<usize>,
    expected_num_embeddings: Option<Vec<u64>>,
}

/// Returns `true` when `model_dir` ships `tokenizer.json` and 1214 Engram config fields
/// (`engram_vocab_size`, `engram_max_ngram_size`, `engram_n_heads`) needed to synthesize
/// `engram_hash.safetensors` deterministically.
pub(crate) fn can_synthesize_1214_hash(model_dir: &Path) -> bool {
    model_dir.join("tokenizer.json").is_file() && read_hash_config(model_dir).is_ok()
}

fn read_hash_config(model_dir: &Path) -> Result<EngramHashConfig> {
    let raw = fs::read_to_string(model_dir.join("config.json"))
        .with_context(|| format!("missing config.json in {}", model_dir.display()))?;
    let root: Value = serde_json::from_str(&raw).context("invalid config.json")?;
    let text = root.get("text_config").unwrap_or(&root);
    let req_u64 = |k: &str| -> Result<u64> {
        text.get(k)
            .or_else(|| root.get(k))
            .and_then(Value::as_u64)
            .with_context(|| format!("config.json missing '{k}'"))
    };
    let engram_vocab_size = req_u64("engram_vocab_size")?;
    let max_ngram_size = usize::try_from(req_u64("engram_max_ngram_size")?)
        .context("engram_max_ngram_size overflow")?;
    let n_heads = usize::try_from(req_u64("engram_n_heads")?).context("engram_n_heads overflow")?;
    ensure!(
        engram_vocab_size >= 2 && max_ngram_size >= 2 && n_heads >= 1,
        "invalid Engram hash config: vocab={engram_vocab_size}, max_ngram={max_ngram_size}, n_heads={n_heads}"
    );
    let expected_compressed_vocab = text
        .get("engram_compressed_vocab_size")
        .or_else(|| root.get("engram_compressed_vocab_size"))
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    let expected_num_embeddings = text
        .get("engram_num_embeddings")
        .or_else(|| root.get("engram_num_embeddings"))
        .and_then(Value::as_array)
        .and_then(|arr| arr.iter().map(Value::as_u64).collect::<Option<Vec<_>>>());
    Ok(EngramHashConfig {
        engram_vocab_size,
        max_ngram_size,
        n_heads,
        expected_compressed_vocab,
        expected_num_embeddings,
    })
}

fn build_engram_normalizer() -> Result<Sequence> {
    let r_ws = Replace::new(ReplacePattern::Regex(r"[ \t\r\n]+".to_string()), " ")
        .map_err(|e| anyhow::anyhow!("failed building whitespace regex normalizer: {e}"))?;
    let r_single = Replace::new(ReplacePattern::Regex(r"^ $".to_string()), "\u{e000}")
        .map_err(|e| anyhow::anyhow!("failed building sentinel regex normalizer: {e}"))?;
    let r_restore = Replace::new(ReplacePattern::String("\u{e000}".to_string()), " ")
        .map_err(|e| anyhow::anyhow!("failed building sentinel restore normalizer: {e}"))?;
    Ok(Sequence::new(vec![
        NFKC.into(),
        NFD.into(),
        StripAccents.into(),
        Lowercase.into(),
        r_ws.into(),
        r_single.into(),
        Strip::new(true, true).into(),
        r_restore.into(),
    ]))
}

/// Builds the compressed token equivalence map matching `inference/engram.py`.
pub(crate) fn build_compressed_token_map(tokenizer: &Tokenizer) -> Result<(Vec<i32>, usize)> {
    let normalizer = build_engram_normalizer()?;
    let vocab_size = tokenizer.get_vocab_size(true);
    let mut key_to_new: HashMap<String, i32> = HashMap::with_capacity(vocab_size);
    let mut lookup = Vec::with_capacity(vocab_size);
    for token_id in 0..vocab_size {
        let tid = u32::try_from(token_id).context("token id exceeds u32")?;
        let text = tokenizer
            .decode(&[tid], false)
            .map_err(|e| anyhow::anyhow!("tokenizer decode failed for token {token_id}: {e}"))?;
        let key = if text.contains('\u{fffd}') {
            tokenizer.id_to_token(tid).unwrap_or(text)
        } else {
            let mut ns = NormalizedString::from(text.as_str());
            normalizer
                .normalize(&mut ns)
                .map_err(|e| anyhow::anyhow!("normalizer failed for token {token_id}: {e}"))?;
            let norm = ns.get();
            if norm.is_empty() {
                text
            } else {
                norm.to_string()
            }
        };
        let next_id = i32::try_from(key_to_new.len()).context("compressed vocab exceeds i32")?;
        let new_id = *key_to_new.entry(key).or_insert(next_id);
        lookup.push(new_id);
    }
    Ok((lookup, key_to_new.len()))
}

fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) {
        return false;
    }
    let mut d = 5u64;
    while d.saturating_mul(d) <= n {
        if n.is_multiple_of(d) || n.is_multiple_of(d + 2) {
            return false;
        }
        d += 6;
    }
    true
}

fn find_next_prime(start: u64, seen: &HashSet<u64>) -> u64 {
    let mut c = start.saturating_add(1);
    while !is_prime_u64(c) || seen.contains(&c) {
        c = c.saturating_add(1);
    }
    c
}

/// Computes per-layer `(primes, offsets)` matching `EngramLayout.from_args` in `engram.py`.
pub(crate) fn compute_primes_and_offsets(
    num_layers: usize,
    max_ngram_size: usize,
    n_heads: usize,
    engram_vocab_size: u64,
) -> Result<(Vec<i64>, Vec<i64>)> {
    let heads_per_layer = (max_ngram_size - 1)
        .checked_mul(n_heads)
        .context("heads_per_layer overflow")?;
    let mut seen = HashSet::with_capacity(num_layers * heads_per_layer);
    let mut primes = Vec::with_capacity(num_layers * heads_per_layer);
    let mut offsets = Vec::with_capacity(num_layers * heads_per_layer);

    for _ in 0..num_layers {
        let mut running = 0i64;
        for _ in 0..(max_ngram_size - 1) {
            let mut cur = engram_vocab_size - 1;
            for _ in 0..n_heads {
                cur = find_next_prime(cur, &seen);
                seen.insert(cur);
                let p = i64::try_from(cur).context("engram prime exceeds i64")?;
                offsets.push(running);
                primes.push(p);
                running = running
                    .checked_add(p)
                    .context("engram offset sum overflow")?;
            }
        }
    }
    Ok((primes, offsets))
}

// ============================================================================
// Exact NumPy SeedSequence + PCG64 (XSL-RR-128/64) + Lemire bounded integers
// ============================================================================

const PCG64_MULT: u128 = (2_549_297_995_355_413_924u128 << 64) | 4_865_540_595_714_422_341u128;

fn np_hashmix(mut v: u32, hc: &mut u32) -> u32 {
    v ^= *hc;
    *hc = hc.wrapping_mul(0x931E_8875);
    v = v.wrapping_mul(*hc);
    v ^ (v >> 16)
}

fn np_mix(x: u32, y: u32) -> u32 {
    let r = x
        .wrapping_mul(0xCA01_F9DD)
        .wrapping_sub(y.wrapping_mul(0x4973_F715));
    r ^ (r >> 16)
}

fn numpy_seed_sequence_u64x4(seed: u64) -> [u64; 4] {
    let mut entropy = [0u32; 2];
    let mut ent_len = 0usize;
    if seed == 0 {
        ent_len = 1;
    } else {
        let mut s = seed;
        while s > 0 {
            entropy[ent_len] = (s & 0xFFFF_FFFF) as u32;
            ent_len += 1;
            s >>= 32;
        }
    }
    let mut pool = [0u32; 4];
    let mut hc = 0x43B0_D7E5u32;
    for (i, slot) in pool.iter_mut().enumerate() {
        let v = if i < ent_len { entropy[i] } else { 0 };
        *slot = np_hashmix(v, &mut hc);
    }
    for i_src in 0..4 {
        for i_dst in 0..4 {
            if i_src != i_dst {
                let h = np_hashmix(pool[i_src], &mut hc);
                pool[i_dst] = np_mix(pool[i_dst], h);
            }
        }
    }
    let mut hc2 = 0x8B51_F9DDu32;
    let mut words = [0u32; 8];
    for (i, w) in words.iter_mut().enumerate() {
        let mut dv = pool[i % 4] ^ hc2;
        hc2 = hc2.wrapping_mul(0x58F3_8DED);
        dv = dv.wrapping_mul(hc2);
        *w = dv ^ (dv >> 16);
    }
    [
        (words[0] as u64) | ((words[1] as u64) << 32),
        (words[2] as u64) | ((words[3] as u64) << 32),
        (words[4] as u64) | ((words[5] as u64) << 32),
        (words[6] as u64) | ((words[7] as u64) << 32),
    ]
}

struct NumpyPcg64 {
    state: u128,
    inc: u128,
    has_u32: bool,
    cached_u32: u32,
}

impl NumpyPcg64 {
    fn from_seed(seed: u64) -> Self {
        let s = numpy_seed_sequence_u64x4(seed);
        let initstate = ((s[0] as u128) << 64) | (s[1] as u128);
        let initseq = ((s[2] as u128) << 64) | (s[3] as u128);
        let mut rng = Self {
            state: 0,
            inc: (initseq << 1) | 1,
            has_u32: false,
            cached_u32: 0,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    #[inline]
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG64_MULT).wrapping_add(self.inc);
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.step();
        let x = ((self.state >> 64) as u64) ^ (self.state as u64);
        let rot = (self.state >> 122) as u32;
        x.rotate_right(rot)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        if self.has_u32 {
            self.has_u32 = false;
            return self.cached_u32;
        }
        let v = self.next_u64();
        self.has_u32 = true;
        self.cached_u32 = (v >> 32) as u32;
        v as u32
    }

    /// Exact match for `np.random.default_rng(seed).integers(0, bound, size=count, dtype=np.int64)`.
    fn integers_u64(&mut self, bound: u64, count: usize) -> Vec<u64> {
        if bound <= 1 {
            return vec![0; count];
        }
        let rng = bound - 1;
        let mut out = Vec::with_capacity(count);
        if rng <= u32::MAX as u64 {
            let b = bound;
            let t = ((1u64 << 32) - b) % b;
            for _ in 0..count {
                let mut m = (self.next_u32() as u64) * b;
                let mut l = (m as u32) as u64;
                if l < b {
                    while l < t {
                        m = (self.next_u32() as u64) * b;
                        l = (m as u32) as u64;
                    }
                }
                out.push(m >> 32);
            }
        } else {
            let b = bound as u128;
            let t = bound.wrapping_neg() % bound;
            for _ in 0..count {
                let mut m = (self.next_u64() as u128) * b;
                let mut l = m as u64;
                if l < bound {
                    while l < t {
                        m = (self.next_u64() as u128) * b;
                        l = m as u64;
                    }
                }
                out.push((m >> 64) as u64);
            }
        }
        out
    }
}

/// Computes odd hash multipliers matching `compute_hash_multipliers` in `inference/engram.py`.
pub(crate) fn compute_hash_multipliers(
    layer_ids: &[usize],
    max_ngram_size: usize,
    compressed_vocab_size: usize,
) -> Result<Vec<i64>> {
    ensure!(
        compressed_vocab_size > 0,
        "compressed_vocab_size must be > 0"
    );
    let bound = ((i64::MAX as u64) / (compressed_vocab_size as u64) / 2).max(1);
    let mut out = Vec::with_capacity(layer_ids.len() * max_ngram_size);
    for &lid in layer_ids {
        let seed = 10_007u64
            .checked_mul(lid as u64)
            .context("engram multiplier seed overflow")?;
        let mut rng = NumpyPcg64::from_seed(seed);
        for v in rng.integers_u64(bound, max_ngram_size) {
            let odd = v
                .checked_mul(2)
                .and_then(|x| x.checked_add(1))
                .and_then(|x| i64::try_from(x).ok())
                .context("engram multiplier overflow")?;
            out.push(odd);
        }
    }
    Ok(out)
}

/// Synthesizes all 4 `engram_hash.safetensors` tensors from `config.json` + `tokenizer.json`.
pub(crate) fn synthesize_1214_engram_hash(
    model_dir: &Path,
    layers: &[usize],
) -> Result<SynthesizedEngramHash> {
    let cfg = read_hash_config(model_dir)?;
    let tok_path = model_dir.join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
        anyhow::anyhow!(
            "failed loading tokenizer '{}' for 1214 Engram hash synthesis: {e}",
            tok_path.display()
        )
    })?;
    let (token_map, compressed_vocab_size) = build_compressed_token_map(&tokenizer)?;
    if let Some(expected) = cfg.expected_compressed_vocab
        && compressed_vocab_size != expected
    {
        bail!(
            "synthesized Engram compressed vocab size {compressed_vocab_size} != config.json \
             engram_compressed_vocab_size {expected} (check tokenizer.json normalization parity)"
        );
    }
    let heads_per_layer = (cfg.max_ngram_size - 1) * cfg.n_heads;
    let (primes, offsets) = compute_primes_and_offsets(
        layers.len(),
        cfg.max_ngram_size,
        cfg.n_heads,
        cfg.engram_vocab_size,
    )?;
    if let Some(ref exp_rows) = cfg.expected_num_embeddings
        && exp_rows.len() == layers.len()
    {
        for (i, &exp) in exp_rows.iter().enumerate() {
            let last = (i + 1) * heads_per_layer - 1;
            let got = (offsets[last] + primes[last]) as u64;
            ensure!(
                got == exp,
                "synthesized Engram layer {} row count {got} != config.json engram_num_embeddings {exp}",
                layers[i]
            );
        }
    }
    let multipliers = compute_hash_multipliers(layers, cfg.max_ngram_size, compressed_vocab_size)?;
    Ok(SynthesizedEngramHash {
        token_map,
        primes,
        offsets,
        multipliers,
        compressed_vocab_size,
        num_layers: layers.len(),
        heads_per_layer,
        max_ngram_size: cfg.max_ngram_size,
    })
}

pub(crate) fn i32_slice_le_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(crate) fn i64_slice_le_bytes(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numpy_pcg64_multipliers_and_primes_match_1214_engram_py_bit_exact() {
        // Golden values directly from official DeepSeek-V4.1-Flash-1214 `inference/engram.py`
        // under NumPy 2.3.5 (layers=[1,14], max_ngram=4, n_heads=8, vocab=16_000_000, comp=99_092).
        let (primes, offsets) = compute_primes_and_offsets(2, 4, 8, 16_000_000).unwrap();
        assert_eq!(primes.len(), 48);
        assert_eq!(offsets.len(), 48);
        assert_eq!(
            &primes[0..4],
            &[16_000_057, 16_000_079, 16_000_081, 16_000_097]
        );
        assert_eq!(primes[23], 16_000_463);
        assert_eq!(primes[24], 16_000_477);
        assert_eq!(primes[47], 16_000_889);
        assert_eq!(offsets[0], 0);
        assert_eq!(offsets[23] + primes[23], 384_006_168);
        assert_eq!(offsets[47] + primes[47], 384_016_682);

        let mults = compute_hash_multipliers(&[1, 14], 4, 99_092).unwrap();
        assert_eq!(
            mults,
            vec![
                76_632_096_046_245,
                4_839_876_093_313,
                35_959_672_319_349,
                73_987_337_458_391,
                67_716_810_739_261,
                51_510_806_800_915,
                30_921_347_202_721,
                82_619_226_485_591,
            ]
        );

        // Also verify small-bound (<= u32::MAX) buffered 32-bit Lemire path against NumPy 2.3.5.
        let mut rng = NumpyPcg64::from_seed(10_007);
        assert_eq!(
            rng.integers_u64(1000, 8),
            vec![149, 823, 619, 51, 547, 386, 299, 794]
        );
    }

    #[test]
    fn compressed_token_map_normalizes_case_accents_whitespace_and_sentinel() {
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<pad>": 0,
                    "The": 1,
                    " the ": 2,
                    "THE": 3,
                    "caf\u{00e9}": 4,
                    "cafe": 5,
                    " ": 6,
                    "\t\n": 7,
                    "a\tb": 8,
                    "a b": 9
                },
                "unk_token": "<pad>"
            },
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null
        });
        let tok = Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap();
        let (map, comp_vocab) = build_compressed_token_map(&tok).unwrap();
        assert_eq!(map.len(), 10);
        // "The", " the ", "THE" collapse to the same compressed id.
        assert_eq!(map[1], map[2]);
        assert_eq!(map[1], map[3]);
        // "café" and "cafe" collapse via NFD + StripAccents.
        assert_eq!(map[4], map[5]);
        // Single space " " and "\t\n" collapse to " " (protected from Strip via sentinel \ue000).
        assert_eq!(map[6], map[7]);
        assert_ne!(map[6], map[0]);
        // Internal whitespace collapses to single space.
        assert_eq!(map[8], map[9]);
        assert_eq!(comp_vocab, 5);
    }
}
