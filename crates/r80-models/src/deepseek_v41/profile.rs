// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Opt-in Rank-0 CUDA-Event Layer Profiler (`ONECAT_LAYER_PROFILE=1`).
//
// Zero overhead when OFF (`Option<LayerProfiler>` is `None`; env var parsed once via `OnceLock`).
// Safe alongside CUDA Graph capture (automatically suppressed while capturing; profiles eager
// prefill/decode steps with full per-component CUDA-event breakdown and external DSpark5 timing).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use anyhow::Result;
use r80_ops::{Event, OnecatStream, Session};
use tracing::info;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(usize)]
pub(super) enum ProfileBucket {
    Ingress = 0,
    Engram = 1,
    MlaQkv = 2,
    MlaComp = 3,
    MlaIdx = 4,
    MlaAttn = 5,
    MlaWo = 6,
    MlaAr = 7,
    Mhc = 8,
    FitqMoe = 9,
    Mxfp4Moe = 10,
    MoeAr = 11,
    LmHead = 12,
}

const NUM_BUCKETS: usize = 13;

#[inline]
fn layer_profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("ONECAT_LAYER_PROFILE") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ),
        Err(_) => false,
    })
}

#[inline]
fn layer_profile_every() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("ONECAT_LAYER_PROFILE_EVERY")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(16)
    })
}

struct ProfileState {
    step_idx: u64,
    dspark_idx: u64,
    active: bool,
    next_ev: usize,
    spans: Vec<(ProfileBucket, usize, usize)>,
}

pub(super) struct LayerProfiler {
    capturing: AtomicBool,
    every: u64,
    events: Vec<Event>,
    dspark_start: Event,
    dspark_end: Event,
    state: Mutex<ProfileState>,
}

impl LayerProfiler {
    pub(super) fn new_if_enabled(
        sess: &Session,
        rank: usize,
        num_layers: usize,
    ) -> Result<Option<Self>> {
        if rank != 0 || !layer_profile_enabled() {
            return Ok(None);
        }
        let cap = (num_layers.max(1) * 48 + 64).min(4096);
        let mut events = Vec::with_capacity(cap);
        for _ in 0..cap {
            events.push(Event::new(sess, true)?);
        }
        let dspark_start = Event::new(sess, true)?;
        let dspark_end = Event::new(sess, true)?;
        let every = layer_profile_every();
        info!(
            every,
            events = cap,
            "ONECAT_LAYER_PROFILE=1 enabled on rank 0 (CUDA-event component breakdown)"
        );
        Ok(Some(Self {
            capturing: AtomicBool::new(false),
            every,
            events,
            dspark_start,
            dspark_end,
            state: Mutex::new(ProfileState {
                step_idx: 0,
                dspark_idx: 0,
                active: false,
                next_ev: 0,
                spans: Vec::with_capacity(cap / 2),
            }),
        }))
    }

    #[inline]
    pub(super) fn set_capturing(&self, capturing: bool) {
        self.capturing.store(capturing, Ordering::Relaxed);
    }

    pub(super) fn begin_step(&self, num_tokens: i32) {
        if self.capturing.load(Ordering::Relaxed) {
            if let Ok(mut st) = self.state.lock() {
                st.active = false;
            }
            return;
        }
        if let Ok(mut st) = self.state.lock() {
            st.step_idx = st.step_idx.wrapping_add(1);
            st.active = num_tokens > 32 || (st.step_idx % self.every) == 0;
            st.next_ev = 0;
            st.spans.clear();
        }
    }

    #[inline]
    pub(super) fn mark(&self, stream: OnecatStream) -> Option<usize> {
        if self.capturing.load(Ordering::Relaxed) {
            return None;
        }
        let idx = {
            let Ok(mut st) = self.state.lock() else {
                return None;
            };
            if !st.active || st.next_ev >= self.events.len() {
                return None;
            }
            let i = st.next_ev;
            st.next_ev += 1;
            i
        };
        if self.events[idx].record(stream).is_err() {
            return None;
        }
        Some(idx)
    }

    #[inline]
    pub(super) fn record_span(
        &self,
        bucket: ProfileBucket,
        start: Option<usize>,
        stream: OnecatStream,
    ) {
        let Some(s) = start else {
            return;
        };
        let Some(e) = self.mark(stream) else {
            return;
        };
        if let Ok(mut st) = self.state.lock() {
            st.spans.push((bucket, s, e));
        }
    }

    pub(super) fn end_step(&self, num_tokens: i32) {
        let (step_idx, last_ev, spans) = {
            let Ok(mut st) = self.state.lock() else {
                return;
            };
            if !st.active {
                return;
            }
            st.active = false;
            if st.spans.is_empty() || st.next_ev == 0 {
                return;
            }
            (st.step_idx, st.next_ev - 1, std::mem::take(&mut st.spans))
        };
        if self.events[last_ev].sync().is_err() {
            return;
        }
        let mut ms = [0.0f64; NUM_BUCKETS];
        for (bucket, s, e) in &spans {
            if let Ok(us) = Event::elapsed_us(&self.events[*s], &self.events[*e]) {
                ms[*bucket as usize] += (us as f64) * 1e-3;
            }
        }
        let mla_qkv = ms[ProfileBucket::MlaQkv as usize];
        let mla_comp = ms[ProfileBucket::MlaComp as usize];
        let mla_idx = ms[ProfileBucket::MlaIdx as usize];
        let mla_attn = ms[ProfileBucket::MlaAttn as usize];
        let mla_wo = ms[ProfileBucket::MlaWo as usize];
        let mla_tot = mla_qkv + mla_comp + mla_idx + mla_attn + mla_wo;
        let total: f64 = ms.iter().sum();
        let kind = if num_tokens > 32 { "prefill" } else { "decode" };
        info!(
            target: "onecat_profile",
            "[layer-profile] {kind} step={step_idx} tokens={num_tokens} total={total:.2}ms | \
             engram={:.2} mla={mla_tot:.2}(qkv={mla_qkv:.2} comp={mla_comp:.2} idx={mla_idx:.2} attn={mla_attn:.2} wo={mla_wo:.2}) \
             mla_ar={:.2} mhc={:.2} fitq={:.2} mxfp4={:.2} moe_ar={:.2} lm_head={:.2} ingress={:.2}",
            ms[ProfileBucket::Engram as usize],
            ms[ProfileBucket::MlaAr as usize],
            ms[ProfileBucket::Mhc as usize],
            ms[ProfileBucket::FitqMoe as usize],
            ms[ProfileBucket::Mxfp4Moe as usize],
            ms[ProfileBucket::MoeAr as usize],
            ms[ProfileBucket::LmHead as usize],
            ms[ProfileBucket::Ingress as usize],
        );
    }

    pub(super) fn begin_dspark(&self, stream: OnecatStream) -> Option<u64> {
        if self.capturing.load(Ordering::Relaxed) {
            return None;
        }
        let idx = {
            let Ok(mut st) = self.state.lock() else {
                return None;
            };
            st.dspark_idx = st.dspark_idx.wrapping_add(1);
            if (st.dspark_idx % self.every) != 0 {
                return None;
            }
            st.dspark_idx
        };
        self.dspark_start.record(stream).ok()?;
        Some(idx)
    }

    pub(super) fn end_dspark(
        &self,
        tag: Option<u64>,
        batch: usize,
        steps: usize,
        graphed: bool,
        stream: OnecatStream,
    ) {
        let Some(idx) = tag else {
            return;
        };
        if self.dspark_end.record(stream).is_err() || self.dspark_end.sync().is_err() {
            return;
        }
        if let Ok(us) = Event::elapsed_us(&self.dspark_start, &self.dspark_end) {
            let mode = if graphed { "graph" } else { "eager" };
            info!(
                target: "onecat_profile",
                "[layer-profile] dspark({mode}) step={idx} batch={batch} steps={steps} total={:.2}ms",
                (us as f64) * 1e-3,
            );
        }
    }
}
