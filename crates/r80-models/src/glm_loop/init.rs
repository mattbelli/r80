// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Start-up of a GLM-5.4 rank: weights, working memory, then context in what is left.

use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};
use r80_ops::mem as ops_mem;
use r80_ops::{DevicePtr, OnecatStream, Session, device_query};
use r80_plan::{ModelConfig, SM70ExecutionPlan, STAGING_BLOCKS_PER_SLOT, staging_slots};
use r80_weights::{WORD_TABLE_FILE, WeightArena};
use tracing::info;

use crate::LinearWeight;
use crate::blocks::dflash2::DrafterSource;
use crate::blocks::{
    HostWordTable, LmHeadConfig, LmHeadWeight, StepDeviceStaging, StepStagingConfig, UnifiedLmHead,
    resolve_max_batch,
};
use crate::deepseek_v41::PipelineStageConfig;

use super::attention::WINDOW;
use super::buffers::{Buffers, Widest};
use super::cache::{ContextCache, LayerKinds};
use super::draft::{self, Share};
use super::halves::{EXPERT_ROWS, WHOLE_ROWS, piece_rows};
use super::link::StageLink;
use super::pictures::{Pictures, Turns};
use super::schedule::Schedule;
use super::shape::{CacheShape, Fit, ROW, Wanted};
use super::side::SideStream;
use super::tiers::{TierPlan, check_ram};
use super::weights::{FfnWeights, GlmLayer, LoopGate, Turning};
use super::{Dims, GlmLoopRank, dense};

const MIN_STEP_TOKENS: usize = 256;
/// Rows of the widest verify step of one sequence.
pub(super) const WIDEST_ROWS: usize = 32;
/// Threads that read the word table from disk.
const LOAD_THREADS: usize = 8;
const MIB: u64 = 1024 * 1024;
/// Stays free for captured steps and what the libraries take, on a stage with the head for
/// sampling as well. All steps of a server for four sequences took 140 to 360 MiB. The card
/// programs are not part of it: they are loaded before the free memory is measured.
const HEADROOM: u64 = 384 * MIB;
const HEADROOM_HEAD: u64 = 640 * MIB;
/// Room for this many contexts of full length per slot is enough: the rest of the memory stays free.
const KEPT_CONTEXTS: usize = 4;

fn dims(cfg: &ModelConfig, plan: &SM70ExecutionPlan) -> Result<Dims> {
    let spec = cfg
        .glm_loop
        .as_ref()
        .context("the config has no `glm_loop` part")?;
    let d = Dims {
        hidden: cfg.hidden_size,
        q_lora: spec.q_lora_rank,
        latent: spec.kv_lora_rank,
        key: spec.qk_nope_head_dim,
        rope: spec.qk_rope_head_dim,
        value: spec.v_head_dim,
        rope_theta: cfg.rope_theta as f32,
        rms_eps: cfg.rms_norm_eps,
        index_heads: cfg.dsa_num_heads,
        index_dim: cfg.dsa_head_dim,
        index_topk: cfg.dsa_topk,
        index_eps: cfg.dsa_norm_eps,
        experts: cfg.num_experts,
        top_k: cfg.num_experts_per_tok,
        routed_scale: cfg.moe_routed_scale,
        block_size: plan.block_size as i32,
        max_batch: resolve_max_batch(plan),
        max_context: plan.max_context,
        graph_max_kv_len: plan.max_context as i32,
    };
    ensure!(
        d.latent + d.rope == ROW && d.index_dim == 128 && d.index_heads == 32,
        "the attention kernels do not fit {} + {} values per row and {} index heads of {}",
        d.latent,
        d.rope,
        d.index_heads,
        d.index_dim
    );
    Ok(d)
}

impl Dims {
    /// Words that a verify step checks at most, over all its sequences.
    pub(super) fn verify_tokens(&self) -> usize {
        (self.max_batch * GlmLoopRank::VERIFY_ROWS).max(WIDEST_ROWS)
    }
}

/// The layers whose weights this rank's file holds.
fn stage_layers(arena: &WeightArena, total: usize) -> Result<std::ops::Range<usize>> {
    let here: Vec<usize> = (0..total)
        .filter(|l| arena.has(&format!("layers.{l}.attn_norm.weight")))
        .collect();
    match (here.first(), here.last()) {
        (Some(&first), Some(&last)) if last + 1 - first == here.len() => Ok(first..last + 1),
        (None, _) | (_, None) => bail!("the weights hold no GLM-5.4 layer"),
        _ => bail!("the weights hold the layers {here:?}, which are not in one piece"),
    }
}

/// The head's rows on this rank, its first word and whether the ranks share it.
fn head_share(rows: usize, vocab: usize, rank: usize, tp: usize) -> Result<(usize, usize, bool)> {
    if rows == vocab {
        Ok((rows, 0, false))
    } else {
        ensure!(
            rows * tp == vocab,
            "a head of {rows} rows on each of {tp} ranks for {vocab} words"
        );
        Ok((rows, rank * rows, true))
    }
}

impl GlmLoopRank {
    /// The word a step checks and up to seven drafts behind it.
    pub const VERIFY_ROWS: usize = 8;
    /// Rows of the steps that check words copied from the context.
    pub const WIDE_ROWS: [usize; 2] = [16, WIDEST_ROWS];

    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Self> {
        Self::new_with_pp(sess, arena, model_cfg, plan, rank, None, None)
    }

    pub fn new_with_pp(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
        pp_cfg: Option<PipelineStageConfig>,
        drafter: Option<&DrafterSource<'_>>,
    ) -> Result<Self> {
        let stream = sess.compute_stream();
        let tp_size = plan.tp_size.max(1);
        ensure!(
            plan.dcp_size.max(1) == 1,
            "every GLM-5.4 rank holds the whole context: run with a context split of 1"
        );
        let dims = dims(model_cfg, plan)?;
        let spec = model_cfg
            .glm_loop
            .as_ref()
            .context("the config has no `glm_loop` part")?;
        let range = stage_layers(&arena, spec.num_layers())?;
        let schedule = Schedule::new(spec, range.clone())?;
        ensure!(
            spec.window == WINDOW,
            "the attention kernels read windows of {WINDOW} rows, not {}",
            spec.window
        );

        let words = match model_cfg.unpadded_vocab_size {
            0 => model_cfg.vocab_size,
            words => words,
        };
        let embed = if range.start == 0 {
            let table = arena.pack_dir().join(WORD_TABLE_FILE);
            let table = HostWordTable::open(&table, words, dims.hidden, LOAD_THREADS)?;
            Some((table, words as i32))
        } else {
            None
        };
        let final_norm = arena
            .get_opt("norm.weight")
            .map(|(_, raw)| DevicePtr::from_raw(raw));
        let has_head = LinearWeight::resolve_opt(&arena, "lm_head").is_some();
        ensure!(
            has_head == (range.end == spec.num_layers()) && final_norm.is_some() == has_head,
            "the last norm and the head do not match the layers {range:?}"
        );
        let has_loop = range.contains(&spec.prelude);
        let gates = if has_loop {
            (0..spec.cycles)
                .map(|c| {
                    let part = |name: &str| -> Result<DevicePtr> {
                        let (_, raw) = arena.get(&format!("loop_gates.{c}.{name}"))?;
                        Ok(DevicePtr::from_raw(raw))
                    };
                    Ok(LoopGate {
                        weight: part("weight")?,
                        bias: part("bias")?,
                    })
                })
                .collect::<Result<_>>()?
        } else {
            Vec::new()
        };

        let heads = model_cfg.num_attention_heads.div_ceil(tp_size);
        let turning = Turning::new(sess, spec, heads, stream)?;
        let experts = dims.experts as i32;
        let layers = range
            .clone()
            .map(|id| {
                GlmLayer::bind(sess, &arena, spec, id, experts, &turning, stream)
                    .with_context(|| format!("layer {id}"))
            })
            .collect::<Result<Vec<_>>>()?;
        ops_mem::stream_sync(stream)?;
        drop(turning);

        let max_step = plan
            .prefill_chunk
            .max(dims.verify_tokens())
            .max(MIN_STEP_TOKENS);
        // Three cards sum over PCIe, two over NVLink.
        let in_halves = switch("ONECAT_GLM_HALVES", tp_size == 3);
        let pictures = match &embed {
            Some(_) => Pictures::open(sess, arena.pack_dir(), (rank, tp_size), dims.hidden)?,
            None => None,
        };
        let widest = Widest {
            pictures: pictures.as_ref().map_or(0, Pictures::memory),
            ..widest(&layers, &dims, max_step, piece_rows(in_halves, max_step))?
        };
        let blocks_per_seq = plan.max_context.div_ceil(plan.block_size) + 1;
        let buf = Buffers::new(
            sess,
            &dims,
            &widest,
            schedule.pick_lists,
            has_loop,
            blocks_per_seq,
            stream,
        )?;
        let whole_numbers = if switch("ONECAT_GLM_INT8_DENSE", true) {
            dense::room(sess, &layers, buf.piece_rows)?
        } else {
            None
        };
        let seat = pp_cfg.as_ref().and_then(|cfg| cfg.seat.clone());
        let seat = seat.as_deref();
        // A pipeline with drafts keeps some blocks for itself.
        let staging = match &pp_cfg {
            Some(_) => {
                staging_slots(dims.max_batch, plan.max_concurrency) * STAGING_BLOCKS_PER_SLOT
            }
            None => 0,
        };
        let link = StageLink::new(
            sess,
            pp_cfg,
            rank,
            tp_size,
            dims.hidden,
            max_step,
            embed.is_some(),
            has_head,
            stream,
        )?;
        let lm_head = head(sess, &arena, model_cfg, plan, &dims, rank, tp_size, stream)?;
        // Before the free memory is measured: the context takes what the drafter leaves.
        let share = Share { rank, tp_size };
        let mut drafter = drafter
            .filter(|_| has_head)
            .map(|from| draft::load(sess, from, share, model_cfg, &dims, max_step, &schedule))
            .transpose()?;

        let searches: Vec<bool> = layers.iter().map(|l| l.index.is_some()).collect();
        let in_loop: Vec<bool> = range
            .clone()
            .map(|l| spec.loop_range().contains(&l))
            .collect();
        let shape = CacheShape {
            layers: layers.len(),
            index_layers: searches.iter().filter(|&&s| s).count(),
            index_dim: dims.index_dim,
            looped: if has_loop { spec.looped } else { 0 },
            window: spec.window,
            block_size: plan.block_size,
            max_batch: dims.max_batch,
            max_step,
            drafter_slot: drafter.as_ref().map_or(0, |d| d.slot_bytes()),
            kept_searches: searches
                .iter()
                .zip(&in_loop)
                .filter(|&(&s, &l)| s && l)
                .count(),
            picks: dims.index_topk,
        };
        let headroom = if has_head { HEADROOM_HEAD } else { HEADROOM };
        ops_mem::stream_sync(stream)?;
        let free = device_query(sess.device_id())?.free_vram_bytes;
        let room = free.saturating_sub(headroom) as usize;
        let wanted = Wanted {
            least: blocks_per_seq + staging,
            most: KEPT_CONTEXTS * dims.max_batch * blocks_per_seq,
            // Leaves memory of the cards to other programs: the rows of all further context go to CPU RAM.
            most_on_card: number("ONECAT_GLM_CARD_CONTEXT")?
                .map_or(usize::MAX, |tokens: usize| tokens / plan.block_size),
            ram_granule: sess.mapped_granule()?,
        };
        // The card with the least room decides for all: they keep the same blocks in the same places.
        let room = match seat {
            Some(seat) => seat.meet(room)?.into_iter().min().unwrap_or(room),
            None => room,
        };
        let mut fit = shape.fit(room, plan.enable_prefix_cache, wanted);
        if let Some(seat) = seat {
            fit = seat.meet(fit)?.into_iter().fold(fit, Fit::least);
        }
        r80_plan::VramBudget::require_blocks(fit.blocks + 1, 16)?;
        let ram_bytes = ram_bytes(&shape, &fit, wanted.ram_granule);
        check_ram(ram_bytes, seat.map_or(tp_size, |_| 1))?;
        let kinds = LayerKinds {
            searches: &searches,
            in_loop: &in_loop,
        };
        let granule = wanted.ram_granule;
        let cache = ContextCache::new(sess, shape, kinds, fit, granule, seat, stream)?;
        if let Some(drafter) = &mut drafter {
            drafter.resize(sess, dims.max_batch + 1 + fit.snapshots, stream)?;
        }
        let step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens: max_step,
                max_batch: dims.max_batch,
                max_pad_tokens: dims.verify_tokens(),
                max_blocks_per_seq_cap: blocks_per_seq,
                dummy_kv_block: cache.dummy_block(),
                dummy_state_slot: cache.dummy_slot(),
                has_slot_mapping: false,
                has_state_slots: true,
                has_token_to_seq: true,
                has_mrope_positions: true,
            },
            stream,
        )?;
        let turns = Turns::new(
            sess,
            model_cfg.mrope_section,
            dims.rope / 2,
            dims.max_batch + 1,
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        info!(
            rank,
            tp_size,
            layers = ?range,
            passes = schedule.passes.len(),
            heads = widest.heads,
            expert_scratch_mib = widest.expert_scratch as u64 / MIB,
            free_mib = free / MIB,
            context_tokens = fit.blocks * plan.block_size,
            on_card = fit.on_card * plan.block_size,
            ram_mib = ram_bytes as u64 / MIB,
            ram_for_all = seat.is_some(),
            kept_slots = fit.snapshots,
            drafts = drafter.is_some(),
            pictures = pictures.is_some(),
            int8_dense = whole_numbers.is_some(),
            "GLM-5.4 stage ready"
        );
        Ok(Self {
            _arena: arena,
            rank,
            tp_size,
            first_layer: range.start,
            dims,
            schedule,
            layers,
            gates,
            embed,
            pictures,
            turns,
            final_norm,
            lm_head,
            step_io,
            cache,
            buf,
            link,
            drafter,
            accel: plan.accel.clone(),
            sums_in_8_bits: switch("ONECAT_GLM_SUMS_IN_8_BITS", tp_size == 3),
            whole_numbers,
            rows_per_sum: number("ONECAT_GLM_ROWS_PER_SUM")?.map_or(max_step, |n: usize| n.max(1)),
            side: SideStream::new(sess, switch("ONECAT_GLM_SIDE_BY_SIDE", true))?,
            whole_rows: if in_halves {
                let own = number("ONECAT_GLM_WHOLE_ROWS")?.unwrap_or(WHOLE_ROWS);
                own.min(piece_rows(in_halves, max_step))
            } else {
                usize::MAX
            },
            expert_rows: number("ONECAT_GLM_EXPERT_ROWS")?
                .unwrap_or(EXPERT_ROWS)
                .min(piece_rows(in_halves, max_step)),
            share_searches: setting("ONECAT_GLM_SHARE_SEARCHES"),
            verifying: false,
        })
    }
}

/// What tests and measurements turn off with `<name>=0` or on with any other number.
fn setting(name: &str) -> Option<bool> {
    std::env::var(name).ok().map(|v| v != "0")
}

fn switch(name: &str, default: bool) -> bool {
    setting(name).unwrap_or(default)
}

/// The number in an environment variable, if there is one.
pub(super) fn number<T: FromStr>(name: &str) -> Result<Option<T>>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    let Ok(text) = std::env::var(name) else {
        return Ok(None);
    };
    let value = text.parse();
    value
        .map(Some)
        .with_context(|| format!("{name}={text} is no number that fits"))
}

/// CPU RAM for the rows of blocks that have no room on this card.
fn ram_bytes(shape: &CacheShape, fit: &Fit, granule: Option<usize>) -> usize {
    match granule {
        Some(granule) if fit.on_card < fit.blocks => {
            let rows = (fit.blocks + 1 - fit.on_card) * shape.block_size;
            shape.layers * TierPlan::bank_bytes(granule, rows)
        }
        _ => 0,
    }
}

fn widest(layers: &[GlmLayer], d: &Dims, tokens: usize, piece: usize) -> Result<Widest> {
    let most = |f: fn(&GlmLayer) -> i32| layers.iter().map(f).max().unwrap_or(0).max(0) as usize;
    let mut expert_scratch = 0;
    for layer in layers {
        if let FfnWeights::Moe(moe) = &layer.ffn {
            let (hidden, top_k) = (d.hidden as i32, d.top_k as i32);
            let need =
                moe.experts
                    .workspace_bytes(piece as i32, hidden, top_k, d.experts as i32)?;
            expert_scratch = expert_scratch.max(need);
        }
    }
    Ok(Widest {
        tokens,
        piece,
        heads: most(|l| l.heads),
        ffn: most(GlmLayer::ffn_width),
        expert_scratch,
        pictures: 0,
    })
}

#[allow(clippy::too_many_arguments)]
fn head(
    sess: &Session,
    arena: &WeightArena,
    cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    dims: &Dims,
    rank: usize,
    tp_size: usize,
    stream: OnecatStream,
) -> Result<UnifiedLmHead> {
    let found = LinearWeight::resolve_opt(arena, "lm_head");
    let rows = found.map_or(0, |w| w.out_features() as usize);
    let weight = match found {
        Some(LinearWeight::Fp16 { weight, .. }) => LmHeadWeight::RawFp16(weight),
        Some(w) => LmHeadWeight::Linear(w),
        None => LmHeadWeight::Inactive,
    };
    let active = rows > 0;
    let (local, first, sharded) = if active {
        head_share(rows, cfg.vocab_size, rank, tp_size)?
    } else {
        (0, 0, false)
    };
    let verify_rows = dims.verify_tokens();
    let mut lm_head = UnifiedLmHead::new(
        sess,
        LmHeadConfig {
            rank,
            tp_size,
            vocab_size: cfg.vocab_size as i32,
            hidden_size: dims.hidden as i32,
            vocab_local: local as i32,
            vocab_offset: first as i32,
            sharded,
            max_logit_rows: verify_rows,
            max_full_logit_rows: dims.max_batch,
            max_last_hidden_rows: verify_rows,
            alloc_packed_argmax: false,
            alloc_verify_tokens: if active { verify_rows.max(64) } else { 0 },
            lm_head_policy: plan.accel.lm_head.policy,
            top1_policy: plan.accel.lm_head_top1.policy,
            weight,
        },
        stream,
    )?
    .with_unpadded_vocab_size(cfg.unpadded_vocab_size as i32);
    // In 8 bits for A100s, in FP16 for V100s. A copy in 4 bits finds the best words faster.
    if active && !lm_head.init_sm8_scan(sess, stream)? {
        lm_head.init_qpn8_qpn4_heads(sess, true, stream)?;
    }
    Ok(lm_head)
}

#[cfg(test)]
mod tests {
    use super::head_share;

    #[test]
    fn head_rows_must_add_up() -> anyhow::Result<()> {
        assert_eq!(head_share(51_648, 154_944, 2, 3)?, (51_648, 103_296, true));
        assert_eq!(head_share(154_880, 154_880, 0, 1)?, (154_880, 0, false));
        assert!(head_share(51_648, 154_880, 0, 3).is_err());
        Ok(())
    }
}
