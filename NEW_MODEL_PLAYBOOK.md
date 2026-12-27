# r80 `sm_80` New Model Playbook (Day-0 / Day-1 Readiness)

This playbook defines the fast path for onboarding new LLM/VLM/MoE/hybrid models into `r80` while keeping kernels and primitives 100% model-agnostic across Ampere (`sm_80` / `sm_86`) and Volta (`sm_70`).

---

## Architectural Guardrails

1. **Model-agnostic Ampere primitives**: Every `sm_80` kernel, C ABI descriptor, packer helper, and quantized block must work for *any* model shape/family without model-prefixed symbols or hardcoded layer IDs:
   - **FITQ 1.0 / 2.0 MoE**: `csrc/sm80/kernels/moe/moe_fitq*_sm80.cu`, `crates/r80-weights/src/pack_fitq.rs` & `pack_fitq2_experts.rs` (`2.0–4.0 bpw` per-expert mixed-bit trellis codes, `t2..t6`, `rot_in_gu`, H128 uniform/rotated TP sharding).
   - **Marlin MXFP4 MoE**: `csrc/sm80/kernels/moe/moe_mxfp4_sm80.cu`.
   - **8-Bit FP8 Dense Tiles**: `csrc/sm80/kernels/gemm/fp8_tiles_sm80.cu`.
   - **SM8 Sign-Magnitude INT8 LM-Head**: `csrc/sm80/kernels/gemm/lm_head_sm8_sm80.cu` + `lm_head_sm8_topk_sm80.cu` + `crates/r80-models/src/blocks/lm_head_quant.rs` (`Sm8LmHeadWeight`).
   - **BF16 GEMV**: `csrc/sm80/kernels/gemm/bf16_gemv_sm80.cu`.
   - **TP=3 / non-dividing TP padding**: `crates/r80-weights/src/pad_for_tp.rs` (`pad_dim_for_tp`, `pad_grouped_heads_for_tp`, `pad_vocab_for_tp`, `pad_2d_bytes`, `pad_householder_heads`).
   - **Comm**: `csrc/sm80/comm/sm80_allreduce.cu` (TP=3 P2P `RingFID_FP32` + P2P=0 `HostShmAllreduce` for CMP 170HX) and `csrc/sm80/comm/sm80_sum8.cu` (8-bit PCIe chain sums).
   - **PP plumbing**: `crates/r80-models/src/pp_stage.rs` (`PpStageRunner` enum isolating `ModelFamily::` dispatch strictly inside `r80-models`, keeping `r80-engine` 100% family-agnostic).
2. **Keep `csrc/sm70` and `csrc/sm80` C ABI headers in lockstep**: Whenever adding a new operator, register its struct and symbol across `csrc/sm{70,80}/include/onecat/`, `abi_layout.cpp`, `test_abi_layout.cu`, and `crates/r80-sys/src/{ffi.rs,abi_layout_tests.rs}`.

---

## Workflow A: Syncing Shared `sm_70` Kernels into `sm_80`

When adding a kernel under `csrc/sm70/` that also needs to run on Ampere `sm_80`:

1. **Run the `sm70 -> sm80` sync helper** (dry-run first, then `--apply`):
   ```bash
   bash tools/v2/sync_sm80_from_sm70.sh          # audit diff, ABI lockstep, m8n8k4 usage
   bash tools/v2/sync_sm80_from_sm70.sh --apply  # copy new/updated sm70 files & inject sm80_mma_compat.cuh
   ```
   - Any file with zero Volta `mma.sync.aligned.m8n8k4` instructions compiles directly for `sm_80`.
   - Any file using `m8n8k4` gets `#include "sm80_mma_compat.cuh"` automatically so it compiles and runs bit-exact on `sm_80` on day 0 (upgrade hot kernels to native `m16n8k16`/`m16n8k32` later without blocking bringup).
2. **Wire `sm80` planning / TP=3 / PP if needed**:
   - Check `crates/r80-plan/src/capabilities.rs` for `supports_pipeline_parallel` and `plan.rs` for TP=3 auto-pad eligibility.
3. **Run the CPU-only verification gate** (cap parallel jobs if GPUs are serving live traffic):
   ```bash
   cmake --build build/sm80 --target 1cat_sm80 test_abi_layout test_sm80_mma_compat -j 20
   ./build/sm80/test_abi_layout && ./build/sm80/test_sm80_mma_compat
   cargo fmt --manifest-path crates/Cargo.toml --all -- --check
   cargo clippy --manifest-path crates/Cargo.toml --workspace --locked --all-targets -j 20 -- -D warnings
   cargo test --manifest-path crates/Cargo.toml --workspace --locked -j 20
   bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . build/sm80
   ./crates/target/release/r80 audit-ptx build/sm80/lib1cat_sm80.so --strict
   ```

---

## Workflow B: 3-File Adapter Recipe for a Brand-New Model

Avoid copying boilerplate — compose the existing shared primitives across 3 thin areas:

1. **Plan & Config (`crates/r80-plan/src/<model>_config.rs`)**:
   - Add the `ModelFamily::<NewModel>` variant + `ModelCapabilities` entry (`supports_pipeline_parallel`, KV layout, SSM/MoE flags).
   - Parse HF `config.json` (and `unpadded_vocab_size` for TP=3 padded packs) into `ModelConfig` and estimate stage-local VRAM.
2. **Streaming Packer (`crates/r80-weights/src/pack_<model>.rs`)**:
   - Reuse `RawSafetensorsStore`, `StreamingOnecwWriter`, and parallel layer writers.
   - Plug in **`pack_fitq::emit_fitq_experts_generic`** or **`pack_fitq2_experts`** whenever FITQ experts are present.
   - Plug in **`pad_for_tp::{pad_dim_for_tp, pad_grouped_heads_for_tp, pad_vocab_for_tp, pad_2d_bytes}`** for TP=3 (and record `unpadded_vocab_size` in patched `config.json`).
   - Emit stage-gated globals (stage 0: embed + vision; last stage: norm + lm_head) and `stage_info.json` for `pp > 1`.
3. **Model Runner (`crates/r80-models/src/<model>/`)**:
   - Compose `LinearWeight`, `UnifiedLmHead::new(...).with_unpadded_vocab_size(...)` (automatically guards padded tail logits and optional `Sm8LmHeadWeight`), `VocabParallelEmbed` (`VocabParallelEmbed::inactive` on non-first PP stages), `StepDeviceStaging`, `HybridGdnPool`, and `r80_ops::moe` / `r80_ops::linear` wrappers.
   - For multi-node PP (`pp_size > 1`), implement `new_with_pp(...)` + `pp_io.rs` and add one arm to `crates/r80-models/src/pp_stage.rs` (`PpStageRunner` + `build_pp_stage_runner`). Zero changes required in `crates/r80-engine/`.

---

## Hygiene & Verification Invariants

- Every non-`r80-sys` `.rs` file: **`<= 800` LOC** (extract standalone helper modules early).
- Every `.cu`/`.cuh` under `csrc/sm{70,80}/{kernels,comm}`: **`<= 1500` LOC**.
- Zero `unsafe` in `r80-{models,engine,serve,vision}/src/`.
- Zero `ModelFamily::` branching in `crates/r80-engine/src/`.
- Zero local/stack memory spills across all cubin kernels (`r80 audit-ptx --strict`: `max_lmem=0B`, `fails=0`, `sms=['80']`).
