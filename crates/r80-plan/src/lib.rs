// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Deterministic SM70 Execution Planner & Configuration crate.

pub mod accel;
pub mod backend;
pub mod capabilities;
mod capacity;
mod card_room;
pub mod config;
pub mod glm_loop_config;
pub mod inkling2_layout;
pub mod lane;
mod mistral5_budget_ext;
pub mod mistral5_config;
pub mod model_config;
pub mod muse_glimmer_layout;
pub mod plan;
mod qwen4_budget;
pub mod scheduler_config;
mod vram_budget;

pub use accel::{
    AccelDecision, AccelerationProfile, AccelerationRegistry, CommAccelPolicy, GemmAccelPolicy,
    LmHeadAccelPolicy, LmHeadTop1Policy, MoeAccelPolicy, SpecAccelPolicy, pack_has_dflash2,
};
pub use backend::{
    ArchBackend, BackendCapabilities, resolve_backend_library, resolve_backend_library_with_env,
};
pub use capabilities::ModelCapabilities;
pub use capacity::{STAGING_BLOCKS_PER_SLOT, staging_slots};
pub use config::{EngineConfig, KvCodecKind};
pub use glm_loop_config::{GlmLoopSpec, LayerPass};
pub use inkling2_layout::Inkling2CacheLayout;
pub use lane::{PrefillLanePlan, PrefillLaneTier};
pub use model_config::{LayerKind, ModelConfig, ModelFamily, QuantScheme};
pub use muse_glimmer_layout::{MUSE_GLIMMER_DEFAULT_PREFIX_SLOTS, MuseGlimmerSwaLayout};
pub use plan::{
    ContextCapacityBounds, DEFAULT_GRAPH_BUCKETS, KernelSelection, SM70ExecutionPlan, VramBudget,
};
pub use scheduler_config::{
    DEFAULT_PREFIX_STATE_VRAM_RATIO, DEFAULT_SCHEDULE_CONSERVATIVENESS, HybridCheckpointLevelKind,
    MAX_PREFIX_STATE_VRAM_RATIO, MAX_SCHEDULE_CONSERVATIVENESS, MIN_PREFIX_STATE_VRAM_RATIO,
    PdRole, RadixEvictionPolicyKind, SchedulePolicyKind, SchedulerPolicyConfig,
};
pub use vram_budget::{DEFAULT_AUTO_MAX_CONCURRENCY, format_tight_capacity_warning};
