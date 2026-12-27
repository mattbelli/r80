// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — The card of a group that has the least room for context: it limits all of them.

use r80_ops::DeviceInfo;

use crate::accel::{OnecwPackProbe, probe_onecw_pack, probe_rank_arena};
use crate::{EngineConfig, ModelConfig};

#[derive(Debug, Clone, Copy)]
pub(crate) struct CardRoom {
    pub(crate) total_vram_bytes: u64,
    pub(crate) free_vram_bytes: u64,
    pub(crate) pack_probe: Option<OnecwPackProbe>,
}

impl CardRoom {
    /// Most packs give every card the same amount of weights, so the smallest card decides.
    /// GLM-5.4's may give a large card more than a small one: each is judged with its own pack.
    pub(crate) fn tightest(
        config: &EngineConfig,
        model_cfg: &ModelConfig,
        cards: &[&DeviceInfo],
    ) -> Self {
        let pack_dir = if config.pack_dir.as_os_str().is_empty() {
            model_cfg.sources.pack_dir.as_path()
        } else {
            config.pack_dir.as_path()
        };
        let least = |f: fn(&DeviceInfo) -> u64| cards.iter().map(|c| f(c)).min().unwrap_or(0);
        let smallest = Self {
            total_vram_bytes: least(|c| c.total_vram_bytes),
            free_vram_bytes: least(|c| c.free_vram_bytes),
            pack_probe: probe_onecw_pack(pack_dir),
        };
        let (Some(probe), true) = (smallest.pack_probe, model_cfg.glm_loop.is_some()) else {
            return smallest;
        };
        let own = cards.iter().enumerate().filter_map(|(rank, card)| {
            let arena_bytes = probe_rank_arena(pack_dir, rank)?;
            Some(Self {
                total_vram_bytes: card.total_vram_bytes,
                free_vram_bytes: card.free_vram_bytes,
                pack_probe: Some(OnecwPackProbe {
                    arena_bytes,
                    ..probe
                }),
            })
        });
        own.min_by_key(|card| card.left(config)).unwrap_or(smallest)
    }

    /// Bytes behind the weights, below zero if they do not fit.
    fn left(&self, config: &EngineConfig) -> i64 {
        let allowed = self.total_vram_bytes as f64 * f64::from(config.gpu_memory_util);
        let weights = self.pack_probe.map_or(0, |p| p.arena_bytes);
        (allowed as u64).min(self.free_vram_bytes) as i64 - weights as i64
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use serde_json::json;

    use super::*;
    use crate::SM70ExecutionPlan;

    const GB: u64 = 1_000_000_000;

    fn card(device_id: i32, sm_major: i32, total: u64) -> DeviceInfo {
        DeviceInfo {
            device_id,
            sm_major,
            sm_minor: 0,
            sm_count: if sm_major == 7 { 80 } else { 108 },
            sm_clock_mhz: 1500,
            mem_clock_mhz: 1500,
            total_vram_bytes: total,
            free_vram_bytes: total - 400_000_000,
            nvlink_peers_mask: 0b111 & !(1 << device_id),
            ecc_uncorrected: 0,
            name: "card".to_string(),
        }
    }

    /// Rank files without weights that say how much their card must hold.
    fn stage(name: &str, layers: (usize, usize), arenas: &[u64]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("onecat-room-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (rank, arena) in arenas.iter().enumerate() {
            let manifest = serde_json::to_vec(&json!({
                "arena_bytes": arena, "start_layer": layers.0, "end_layer": layers.1, "tensors": []
            }))
            .unwrap();
            let mut file = Vec::new();
            file.extend(b"1CW00001");
            file.extend([1u32, 80].map(u32::to_le_bytes).concat());
            file.extend(
                [80, manifest.len() as u64, 4096]
                    .map(u64::to_le_bytes)
                    .concat(),
            );
            file.resize(80, 0);
            file.extend(manifest);
            std::fs::write(dir.join(format!("rank{rank}.1cw")), file).unwrap();
        }
        dir
    }

    fn plan(pack: &Path, pp: (usize, usize), cards: &[DeviceInfo]) -> anyhow::Result<usize> {
        let plan = strict_plan(pack, pp, cards, 160_000, false)?;
        Ok(plan.vram.kv_capacity_tokens)
    }

    fn strict_plan(
        pack: &Path,
        pp: (usize, usize),
        cards: &[DeviceInfo],
        max_context: usize,
        strict_plan: bool,
    ) -> anyhow::Result<SM70ExecutionPlan> {
        let config = EngineConfig {
            pack_dir: pack.to_path_buf(),
            tp_size: cards.len(),
            pp_size: pp.1,
            pp_stage: pp.0,
            max_context,
            max_concurrency: 4,
            prefill_chunk: 4096,
            gpu_memory_util: 0.97,
            strict_plan,
            ..EngineConfig::default()
        };
        let model = ModelConfig::from_json_value(&crate::glm_loop_config::tests::released())?;
        SM70ExecutionPlan::resolve(&config, cards, &model)
    }

    #[test]
    fn both_stages_of_glm54_fit_their_cards() -> anyhow::Result<()> {
        // The small card has the smaller share of the experts, whichever rank it is.
        let (large, small) = (card(0, 7, 34_070_000_000), card(1, 7, 29_800_000_000));
        let front = stage("front", (0, 18), &[29_900_000_000, 23_800_000_000]);
        let tokens = plan(&front, (0, 2), &[large.clone(), small.clone()])?;
        assert!((200_000..300_000).contains(&tokens), "front: {tokens}");
        // The wrong way round, the weights do not fit.
        let swapped = [0, 1].map(|id| DeviceInfo {
            device_id: id,
            ..[&small, &large][id as usize].clone()
        });
        assert!(plan(&front, (0, 2), &swapped).is_err());

        let back = stage("back", (18, 78), &[70 * GB, 71 * GB, 70 * GB]);
        let cards = [0, 1, 2].map(|id| card(id, 8, 85_100_000_000));
        let tokens = plan(&back, (1, 2), &cards)?;
        assert!((350_000..480_000).contains(&tokens), "back: {tokens}");
        // CPU RAM takes what does not fit, and prompts are still read in chunks as long as asked for.
        let long = strict_plan(&back, (1, 2), &cards, 524_288, true)?;
        assert_eq!((long.max_context, long.prefill_chunk), (524_288, 4096));
        assert!(long.vram.kv_capacity_tokens < 480_000);
        let refused = strict_plan(&back, (1, 2), &cards, 8_000_000, true).unwrap_err();
        assert!(refused.to_string().contains("exceeds maximum"), "{refused}");
        std::fs::remove_dir_all(front)?;
        std::fs::remove_dir_all(back)?;
        Ok(())
    }
}
