# 1CatRT `sm_80` New Model Playbook (Day-0 / Day-1 Readiness)

This playbook defines the fast path for onboarding any new LLM/VLM/MoE/hybrid model into `1catrt-sm80` while keeping our `sm_80` fork minimal, rebase-friendly, and 100% model-agnostic at the kernel/primitive layer.

---

## Architectural Guardrails

1. **Model-agnostic Ampere primitives**: Every `sm_80` kernel, C ABI descriptor, packer helper, and quantized block must work for *any* model shape/family without model-prefixed symbols or hardcoded layer IDs:
   - **FITQ 1.0 MoE**: `csrc/sm80/kernels/moe/moe_fitq*_sm80.cu` (`onecat_moe_fitq_forward`), `crates/onecat-weights/src/pack_fitq.rs` (`t2..t6`, asymmetric codes like `t2p5dt3`, per-layer safetensors `__metadata__` + trellis-shape `[K/16,N/16,2*W]` fallback, `rot_in_gu` default `128`, H128 uniform/rotated TP sharding).
   - **Marlin MXFP4 MoE**: `csrc/sm80/kernels/moe/moe_mxfp4_sm80.cu` (`onecat_moe_mxfp4_marlin_gemm` + `ksum`).
   - **SM8 Sign-Magnitude INT8 LM-Head**: `csrc/sm80/kernels/gemm/lm_head_sm8_sm80.cu` (`onecat_gemm_sm8_lm_head` / `pack_weights`) + `crates/onecat-models/src/blocks/lm_head_quant.rs` (`Sm8LmHeadWeight`).
   - **BF16 GEMV**: `csrc/sm80/kernels/gemm/bf16_gemv_sm80.cu` (`onecat_gemm_bf16_gemv`).
   - **TP=3 / non-dividing TP padding**: `crates/onecat-weights/src/pad_for_tp.rs` (`pad_dim_for_tp`, `pad_grouped_heads_for_tp`, `pad_vocab_for_tp`, `pad_2d_bytes`, `pad_householder_heads`).
   - **Comm**: `csrc/sm80/comm/sm80_allreduce.cu` (TP=3 P2P `flags_tp3_all_reduce` + P2P=0 `HostShmAllreduce` for CMP 170HX).
   - **PP plumbing**: `crates/onecat-models/src/pp_stage.rs` (`PpStageRunner` enum isolating `ModelFamily::` dispatch strictly inside `onecat-models`, keeping `onecat-engine` 100% family-agnostic).
2. **Razor-thin upstream diffs**: Keep edits to existing upstream files minimal and isolate new `sm_80` functionality in standalone files (`*_sm80.cu`, `pack_fitq.rs`, `pad_for_tp.rs`, `pp_stage.rs`) so pulling upstream `1CatAI/1CatRT` model PRs merges cleanly.

---

## Workflow A: Syncing a New Upstream `1CatAI/1CatRT` Model PR into `sm_80` (Minutes)

Upstream `1CatAI/1CatRT` adds new `sm_70` model adapters rapidly. Bring a new upstream model onto Ampere `sm_80` in 4 steps:

1. **Pull / cherry-pick upstream commits** into `crates/` and `csrc/sm70/`.
2. **Run the `sm70 -> sm80` sync helper** (dry-run first, then `--apply`):
   ```bash
   bash tools/v2/sync_sm80_from_sm70.sh          # audit diff, ABI lockstep, m8n8k4 usage
   bash tools/v2/sync_sm80_from_sm70.sh --apply  # copy new/updated sm70 files & inject sm80_mma_compat.cuh
   ```
   - Any file with zero Volta `mma.sync.aligned.m8n8k4` instructions compiles directly for `sm_80`.
   - Any file using `m8n8k4` gets `#include "sm80_mma_compat.cuh"` automatically so it compiles and runs bit-exact on `sm_80` on day 0 (upgrade hot kernels to native `m16n8k16`/`m16n8k32` later without blocking bringup).
   - Ensure `csrc/sm80/include/onecat/` and `csrc/sm70/include/onecat/` stay in 3-way lockstep with `crates/onecat-sys/src/ffi.rs` (`ONECAT_ABI_VERSION` + `abi_layout.cpp` + `test_abi_layout.cu`).
3. **Wire `sm80` planning / TP=3 / PP if needed**:
   - Check `crates/onecat-plan/src/capabilities.rs` for `supports_pipeline_parallel` and `plan.rs` for TP=3 auto-pad eligibility.
4. **Run the CPU-only verification gate** (cap parallel jobs if GPUs are serving live traffic):
   ```bash
   cmake --build build/sm80 --target 1cat_sm80 test_abi_layout test_sm80_mma_compat -j 20
   ./build/sm80/test_abi_layout && ./build/sm80/test_sm80_mma_compat
   cargo fmt --all -- --check
   cargo clippy --workspace --locked --all-targets -j 20 -- -D warnings
   cargo test --workspace --locked -j 20
   bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . build/sm80
   ./crates/target/release/onecat audit-ptx build/sm80/lib1cat_sm80.so --strict
   ```

---

## Workflow B: 3-File Adapter Recipe When We Beat Upstream on a Brand-New Model

When onboarding a new architecture *before* upstream `1CatRT` lands it, avoid copying boilerplate — compose the existing shared primitives across 3 thin files:

1. **Plan & Config (`crates/onecat-plan/src/<model>_config.rs`)**:
   - Add the `ModelFamily::<NewModel>` variant + `ModelCapabilities` entry (`supports_pipeline_parallel`, KV layout, SSM/MoE flags).
   - Parse HF `config.json` (and `unpadded_vocab_size` for TP=3 padded packs) into `ModelConfig` and estimate stage-local VRAM.
2. **Streaming Packer (`crates/onecat-weights/src/pack_<model>.rs`)**:
   - Reuse `RawSafetensorsStore`, `StreamingOnecwWriter`, and `pack_dsv41_layers` / `pack_qwen4_aux` parallel writers.
   - Plug in **`pack_fitq::emit_fitq_experts_generic`** whenever `has_fitq_experts(store, prefix)` is true (handles `t2..t6`, `t2p5dt3`, `rot_in_gu` default `128`, H128 uniform TP=3 and rotated TP=4 sharding automatically).
   - Plug in **`pad_for_tp::{pad_dim_for_tp, pad_grouped_heads_for_tp, pad_vocab_for_tp, pad_2d_bytes}`** for TP=3 (and record `unpadded_vocab_size` in patched `config.json`).
   - Emit stage-gated globals (stage 0: embed + vision; last stage: norm + lm_head) and `stage_info.json` for `pp > 1`.
3. **Model Runner (`crates/onecat-models/src/<model>/`)**:
   - Compose `LinearWeight`, `UnifiedLmHead::new(...).with_unpadded_vocab_size(...)` (automatically guards padded tail logits and optional `Sm8LmHeadWeight`), `VocabParallelEmbed` (`VocabParallelEmbed::inactive` on non-first PP stages), `StepDeviceStaging`, `HybridGdnPool`, and `onecat_ops::moe::{moe_fitq_forward, moe_mxfp4_marlin_gemm}` / `onecat_ops::linear::gemm_bf16_gemv`.
   - For multi-node PP (`pp_size > 1`), implement `new_with_pp(...)` + `pp_io.rs` and add one arm to `crates/onecat-models/src/pp_stage.rs` (`PpStageRunner` + `build_pp_stage_runner`). Zero changes required in `crates/onecat-engine/`.

---

## Hygiene & Verification Invariants

- Every non-`onecat-sys` `.rs` file: **`<= 800` LOC** (extract standalone helper modules early).
- Every `.cu`/`.cuh` under `csrc/sm{70,80}/{kernels,comm}`: **`<= 1500` LOC**.
- Zero `unsafe` in `onecat-{models,engine,serve,vision}/src/`.
- Zero `ModelFamily::` branching in `crates/onecat-engine/src/`.
- Zero local/stack memory spills across all cubin kernels (`onecat audit-ptx --strict`: `max_lmem=0B`, `fails=0`, `sms=['80']`).
