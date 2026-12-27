// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Committed-token `thinking.budget_tokens` TokenMaskProvider.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use r80_engine::request::TokenMaskProvider;

const THINK_PHASE_BEFORE_FIRST: u8 = 0;
const THINK_PHASE_WAIT_OPEN: u8 = 1;
const THINK_PHASE_IN_THINKING: u8 = 2;
const THINK_PHASE_DONE: u8 = 3;

pub(crate) fn single_token_bitmask(token_id: i32, vocab_size: usize) -> Vec<u32> {
    let words = vocab_size.div_ceil(32);
    let mut bits = vec![0u32; words];
    if token_id >= 0 && (token_id as usize) < vocab_size {
        let idx = token_id as usize;
        bits[idx >> 5] |= 1u32 << (idx & 31);
    }
    bits
}

/// Force the reasoning close tag at the budget, then delegate to the inner grammar.
pub struct ThinkingBudgetMask {
    budget_tokens: usize,
    close_token_id: i32,
    close_tag: &'static str,
    open_token_id: Option<i32>,
    implicit_thinking: bool,
    inner: Option<Arc<dyn TokenMaskProvider>>,
    thinking_tokens: AtomicUsize,
    phase: AtomicU8,
}

impl ThinkingBudgetMask {
    pub fn new(
        budget_tokens: usize,
        close_token_id: i32,
        close_tag: &'static str,
        implicit_thinking: bool,
        inner: Option<Arc<dyn TokenMaskProvider>>,
    ) -> Self {
        let init_phase = if implicit_thinking {
            THINK_PHASE_IN_THINKING
        } else {
            THINK_PHASE_BEFORE_FIRST
        };
        Self {
            budget_tokens: budget_tokens.max(1),
            close_token_id,
            close_tag,
            open_token_id: None,
            implicit_thinking,
            inner,
            thinking_tokens: AtomicUsize::new(0),
            phase: AtomicU8::new(init_phase),
        }
    }

    pub fn with_open_think_token(mut self, open_token_id: Option<i32>) -> Self {
        self.open_token_id = open_token_id;
        self
    }

    fn is_in_thinking(&self, prefix: &str) -> bool {
        let phase = self.phase.load(Ordering::Relaxed);
        if phase == THINK_PHASE_DONE || prefix.contains(self.close_tag) {
            return false;
        }
        if phase == THINK_PHASE_IN_THINKING {
            return true;
        }
        let trimmed = prefix.trim_start();
        let opened = self.implicit_thinking
            || trimmed.starts_with("<think>")
            || trimmed.starts_with("[THINK]")
            || trimmed.starts_with("<|content_thinking|>")
            || trimmed.starts_with("<|message_model|><|content_thinking|>")
            || trimmed.starts_with("<|channel>thought")
            || trimmed.starts_with("<|channel>");
        if opened {
            let _ = self.phase.compare_exchange(
                phase,
                THINK_PHASE_IN_THINKING,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
        opened
    }

    fn should_allow_open_think(&self, prefix: &str) -> bool {
        !self.implicit_thinking
            && prefix.is_empty()
            && self.phase.load(Ordering::Relaxed) == THINK_PHASE_BEFORE_FIRST
    }

    fn closed_prefix_for_open(&self) -> String {
        let open_tag = if self.close_tag == "[/THINK]" {
            "[THINK]"
        } else {
            "<think>"
        };
        format!("{open_tag}{}", self.close_tag)
    }

    fn build_thinking_spec_masks(
        &self,
        closed_prefix: &str,
        draft_tokens: &[i32],
        base_step: usize,
        vocab_size: usize,
    ) -> Vec<Option<Vec<u32>>> {
        let mut masks: Vec<Option<Vec<u32>>> = Vec::with_capacity(draft_tokens.len() + 1);
        for j in 0..=draft_tokens.len() {
            if j > 0 && draft_tokens[j - 1] == self.close_token_id {
                if let Some(ref inner) = self.inner
                    && let Some(tail) =
                        inner.spec_verify_bitmasks(closed_prefix, &draft_tokens[j..], vocab_size)
                {
                    masks.extend(tail);
                } else {
                    masks.resize_with(draft_tokens.len() + 1, || None);
                }
                return masks;
            }
            if base_step + j >= self.budget_tokens {
                masks.push(Some(single_token_bitmask(self.close_token_id, vocab_size)));
            } else {
                masks.push(None);
            }
        }
        masks
    }
}

impl TokenMaskProvider for ThinkingBudgetMask {
    fn set_pending_tokens(&self, tokens: &[u32]) {
        if let Some(inner) = &self.inner {
            inner.set_pending_tokens(tokens);
        }
    }

    fn on_tokens_committed(&self, tokens: &[i32]) {
        for &tok in tokens {
            match self.phase.load(Ordering::Relaxed) {
                THINK_PHASE_IN_THINKING => {
                    if tok == self.close_token_id {
                        self.phase.store(THINK_PHASE_DONE, Ordering::Relaxed);
                    } else {
                        self.thinking_tokens.fetch_add(1, Ordering::Relaxed);
                    }
                }
                THINK_PHASE_BEFORE_FIRST => {
                    let next = if self.open_token_id == Some(tok) {
                        THINK_PHASE_IN_THINKING
                    } else if self.open_token_id.is_some() {
                        THINK_PHASE_DONE
                    } else {
                        THINK_PHASE_WAIT_OPEN
                    };
                    self.phase.store(next, Ordering::Relaxed);
                }
                _ => {}
            }
        }
        if let Some(inner) = &self.inner {
            inner.on_tokens_committed(tokens);
        }
    }

    fn allowed_token_mask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
        if self.is_in_thinking(prefix) {
            if self.thinking_tokens.load(Ordering::Relaxed) >= self.budget_tokens {
                let mut mask = vec![0u8; vocab_size];
                if self.close_token_id >= 0 && (self.close_token_id as usize) < vocab_size {
                    mask[self.close_token_id as usize] = 1;
                }
                return Some(mask);
            }
            return None;
        }
        let mut mask = self
            .inner
            .as_ref()
            .and_then(|m| m.allowed_token_mask(prefix, vocab_size))?;
        if self.should_allow_open_think(prefix)
            && let Some(open_id) = self.open_token_id
            && open_id >= 0
            && (open_id as usize) < mask.len()
        {
            mask[open_id as usize] = 1;
        }
        Some(mask)
    }

    fn allowed_token_bitmask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u32>> {
        if self.is_in_thinking(prefix) {
            if self.thinking_tokens.load(Ordering::Relaxed) >= self.budget_tokens {
                return Some(single_token_bitmask(self.close_token_id, vocab_size));
            }
            return None;
        }
        let mut bits = self
            .inner
            .as_ref()
            .and_then(|m| m.allowed_token_bitmask(prefix, vocab_size))?;
        if self.should_allow_open_think(prefix)
            && let Some(open_id) = self.open_token_id
            && open_id >= 0
            && (open_id as usize) < vocab_size
        {
            let idx = open_id as usize;
            bits[idx >> 5] |= 1u32 << (idx & 31);
        }
        Some(bits)
    }

    fn forced_tokens(&self, prefix: &str, vocab_size: usize) -> Vec<i32> {
        if self.is_in_thinking(prefix) {
            if self.thinking_tokens.load(Ordering::Relaxed) >= self.budget_tokens {
                return vec![self.close_token_id];
            }
            return Vec::new();
        }
        if self.should_allow_open_think(prefix) && self.open_token_id.is_some() {
            return Vec::new();
        }
        self.inner
            .as_ref()
            .map_or_else(Vec::new, |m| m.forced_tokens(prefix, vocab_size))
    }

    fn spec_verify_bitmasks(
        &self,
        prefix: &str,
        draft_tokens: &[i32],
        vocab_size: usize,
    ) -> Option<Vec<Option<Vec<u32>>>> {
        if self.is_in_thinking(prefix) {
            let base_step = self.thinking_tokens.load(Ordering::Relaxed);
            let closed_prefix = format!("{prefix}{}", self.close_tag);
            let masks =
                self.build_thinking_spec_masks(&closed_prefix, draft_tokens, base_step, vocab_size);
            return masks.iter().any(Option::is_some).then_some(masks);
        }
        let allow_open = self.should_allow_open_think(prefix);
        let mut masks = match self
            .inner
            .as_ref()
            .and_then(|m| m.spec_verify_bitmasks(prefix, draft_tokens, vocab_size))
        {
            Some(m) => m,
            None => {
                if allow_open
                    && let Some(open_id) = self.open_token_id
                    && draft_tokens.first().copied() == Some(open_id)
                {
                    let mut m = Vec::with_capacity(draft_tokens.len() + 1);
                    m.push(None);
                    m.extend(self.build_thinking_spec_masks(
                        &self.closed_prefix_for_open(),
                        &draft_tokens[1..],
                        0,
                        vocab_size,
                    ));
                    return m.iter().any(Option::is_some).then_some(m);
                }
                return None;
            }
        };
        if allow_open && let Some(open_id) = self.open_token_id {
            if let Some(Some(bits)) = masks.first_mut()
                && open_id >= 0
                && (open_id as usize) < vocab_size
            {
                let idx = open_id as usize;
                bits[idx >> 5] |= 1u32 << (idx & 31);
            }
            if draft_tokens.first().copied() == Some(open_id) {
                let tail = self.build_thinking_spec_masks(
                    &self.closed_prefix_for_open(),
                    &draft_tokens[1..],
                    0,
                    vocab_size,
                );
                masks.truncate(1);
                masks.extend(tail);
            }
        }
        Some(masks)
    }

    fn supports_spec_verify(&self, prefix: &str) -> bool {
        self.inner
            .as_ref()
            .is_none_or(|m| m.supports_spec_verify(prefix))
    }
}

/// Wraps an optional base token mask with [`ThinkingBudgetMask`] when a positive budget and
/// model closing-reasoning token are both present.
pub fn wrap_thinking_budget(
    base_mask: Option<Arc<dyn TokenMaskProvider>>,
    budget: Option<usize>,
    close_think_token: Option<(i32, &'static str)>,
    open_think_token: Option<i32>,
    implicit_thinking: bool,
) -> Option<Arc<dyn TokenMaskProvider>> {
    if let (Some(b), Some((close_id, close_tag))) = (budget.filter(|&n| n > 0), close_think_token) {
        Some(Arc::new(
            ThinkingBudgetMask::new(b, close_id, close_tag, implicit_thinking, base_mask)
                .with_open_think_token(open_think_token),
        ))
    } else {
        base_mask
    }
}
