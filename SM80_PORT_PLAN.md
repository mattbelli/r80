# r80 Ampere (`sm_80`) Port & Architecture Plan — DeepSeek-V4.1-Flash & Mistral 5 Flash

> **Repository**: `r80` (Apache-2.0)
> **Build Toolchain**: Rust `1.95.0` (see `rust-toolchain.toml`) + CUDA 12.8 / 12.9 (`nvcc`, `cmake`, `ninja`, `g++`, `cuobjdump`).
> **Hard Invariants**: Zero Python, zero PyTorch/ATen/libtorch, zero hot-path `getenv()`, `max_lmem == 0B` across all `sm_80` kernels, 1:1 C ABI header ↔ Rust FFI parity, 3-way ABI layout lockstep.

---

## 1. Targets & Workload Matrix

| Target Host | GPUs / Topology | Models | Key Kernel / Comm Requirements |
|---|---|---|---|
| **3× A100 host** | 3× A100 80GB PCIe (`sm_80`, `TP=3`, `P2P=1`, asymmetric PCIe root complex) | **DeepSeek-V4.1-Flash** (`1214` FITQ 2.0 / MXFP4 / `hyb28mx-12t3`), **Mistral 5 Flash** (`NemoChonk-Flash-422B-A24B-Preview` `TP=3` or `PP=3`) | TP=3 support across `plan`/`weights`/`comm`, `RingFID_FP32` / `ring3_round_once` + 8-bit PCIe chain sums (`sm80_sum8.cu`), FITQ `m16n8k32` + MXFP4 `m16n8k16` hybrid MoE, SM8 INT8 `lm_head`, native BF16 |
| **8× CMP 170HX** | 8× CMP 170HX (`sm_80`, 40GB, PCIe Gen4 x4, `P2P=0`, `TP=4 × PP=2`) | **DeepSeek-V4.1-Flash** (`PP=2 × TP=4`), **Mistral 5 Flash** | `HostShmAllreduce` (`oneshot`/`twoshot`/`twoshot_dma`, fixed-rank FP32 accumulation rounded ONCE to BF16/FP16 on wire — zero FP32-cast PCIe doubling), low-VRAM FITQ+MXFP4 |

### Verified Model Geometry
- **DeepSeek-V4.1-Flash-1214**: `hidden=5120`, `40L` + `3L` MTP/DSpark5, `64` Q heads (`head_dim=512`, `qk_rope=64`, `q_lora=1280`, `o_lora=1024`, `o_groups=8`), `32` index heads (`dim=128`, `topk=512`), `384E top-6` (`moe_inter=2304`, `swiglu_limit=10.0`), `hc_mult=4` mHC, Engram `L1/L14`, `vocab=129280`.
- **Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`)**: `dim=5632`, `92L` hybrid (`GDP` + `DSA Sparse MQA-1`), `32` Q heads (`head_dim=256`, NoPE), `DSA` (`8` index heads, `dim=128`, `topk=2048`, `fp8_ds_mla` KV), `GDP` (`40` heads, `qk=128`, `v=64`, `conv=4`, `R=3` Householder), `3`-stream wide residual, `512E top-10` LatentMoE (`latent=1536`, `expert_hidden=7168`, `shortcut_moe_pos1=true`, `clamped_relu2`, MXFP4), `Pixtral ViT` (`30L`, `dim=2048`, `16` heads, `patch=14`, `merge=2`), `MTP depth=3`, `vocab=262144`.

---

## 2. Exact `m8n8k4` Audit & File-by-File Replacement Map

Audit of all 161 files in `csrc/sm70/`:
- **Zero** other Volta-only PTX opcodes exist outside `mma.sync.aligned.m8n8k4.{row.col, row.row, col.row}.f32.f16.f16.f32`.
- `runtime/` (4.1K LOC), `comm/` (8.8K LOC), `vision/` (1.1K LOC), and `include/onecat/` (4.3K LOC) have **zero** `m8n8k4` instructions.
- Of 40 files mentioning `m8n8k4`, 10 are comment-only and **30 files** contain non-comment `m8n8k4` code.
- Only **12 of the 30 files** execute `m8n8k4` at runtime for `deepseek_v41` + `mistral5`.

### Tiered Strategy
- **Phase 1A (Full-ABI Zero-Spill `sm_80` Foundation)**:
  - Introduce `csrc/sm80/kernels/common/sm80_mma_compat.cuh` implementing bit-exact, zero-spill (`lmem == 0B`) quadpair `__shfl_sync` + FP32 FMA replacements for all 3 Volta primitives (`m8n8k4.{rc,rr,cr}`), verified by a CPU 32-lane bit-exact unit test (`test_sm80_mma_compat`).
  - Port `csrc/sm80/` (`lib1cat_sm80.so`, `-DCMAKE_CUDA_ARCHITECTURES=80`) with native `sm_80` cuBLASLt TensorOp BF16/FP16 (`bf16_linear.cu`, `fp16_cublas.cu`), TP=3 + BF16 + `HostShmAllreduce` P2P=0 support in `csrc/sm80/comm/`, and `onecat_query_backend_info()` reporting `sm80`, `min_sm=80`, `max_sm=86`, `ONECAT_CAP_BF16_NATIVE`.
- **Phase 1B (Native Ampere `sm_80` TensorCore Core Kernels — Pure C ABI Extensions)**:
  - Pure-CUDA `sm_80` native TensorCore kernels (zero Torch/ATen, 3-way ABI lockstep):
    1. **FITQ 1.0 / 2.0 MoE** (`mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32` + `ldmatrix` + 4-stage `cp.async`)
    2. **MXFP4 Fast Decode MoE** (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, Marlin E2M1 + UE8M0, deterministic FP32 partials, TP3/TP4)
    3. **Sign-Magnitude INT8 LM Head** (`mma.sync.aligned.m16n8k16` BF16/FP16 + direct FP32 logits + 4-bit top-k scan)
    4. **BF16 Skinny GEMV** (`ga100_bf16_gemv` for `M <= 4`, cuBLASLt BF16 TensorOp for `M > 4`)
    5. **TP=3 P2P `RingFID_FP32` / 8-bit Chain Sums** (`sm80_sum8.cu`) & **P2P=0 `HostShmAllreduce`** (`oneshot`/`twoshot`/`twoshot_dma`, fixed-rank FP32 accumulation rounded ONCE to BF16/FP16)
- **Phase 2 (Native `m16n8k16` Upgrades for Remaining Hot Attention/SSM/FP8 Kernels + Rust Model Wiring)**:
  - Replace compat MMA in the remaining hot DS-V4.1/M5 kernels with native `m16n8k16` + `cp.async` + `ldmatrix`, wire FITQ hybrid & TP=3 padding in `r80-weights`/`r80-models`, add end-to-end BF16 activation lane on `sm80`, and add `PP=2/3` for `mistral5`.

### Complete 30-File `m8n8k4` Replacement Table

| Cat | File (under `csrc/sm80/`) | Used By | Phase 1A Action | Phase 1B / 2 Native `sm_80` Replacement |
|---|---|---|---|---|
| **A (Both — Hot)** | `kernels/common/sm80_common.cuh` | Both + all | Replace Volta MMA with `sm80_mma_m8n8k4_rc` + add `cuda_bf16.h`, `m16n8k16` & `cp.async` primitives | Shared `sm_80` MMA + BF16 + `ldmatrix` primitives |
| **A (Both — Hot)** | `kernels/common/sm70_weight_loaders.cuh` | Both | Route `mma_m8n8k4_f32` through `sm80_mma_compat.cuh` | Native `m16n8k16` FP8/INT8/BF16 weight loaders |
| **A (Both — Hot)** | `kernels/gemm/fp16_gemm_common.cuh` | Both | Route `fp16_mma_m8n8k4_rc` through `sm80_mma_compat.cuh` | Bypassed on `sm_80` by native `bf16`/`fp16` GEMV + cuBLASLt |
| **A (Both — Hot)** | `kernels/gemm/fp16_hmma_decode.cu` | Both | Compat compile + bypass `M > 4` to cuBLASLt `sm_80` TensorOp | Native `m16n8k16` / warp-GEMV decode (`M <= 16`) |
| **A (Both — Hot)** | `kernels/gemm/fp8_gemm_common.cuh` | Both (V41 MLA/shared, M5 LM head) | Route `FP8_MMA_M8N8K4` through `sm80_mma_compat.cuh` | Native `m16n8k16` FP8 tiles (`fp8_tiles_sm80.cu`) + dequant→cuBLASLt prefill |
| **A (Both — Hot)** | `kernels/moe/moe_fused_common.cuh` | Both (`moe_mxfp4_*`) | Route `MOE_MMA_8N8K4` through `sm80_mma_compat.cuh` | Superseded on `sm_80` by `moe_mxfp4_sm80.cu` (`m16n8k16`) + `moe_fitq*_sm80.cu` (`m16n8k32`) |
| **A (Both — Hot)** | `kernels/attention/mla_indexer_v4.cu` | Both (DS-V4.1 & M5 DSA indexer) | Route `V41_IDX4_MMA_8N8K4` via compat; lift `idx_heads in {4,8,32}` guard | Native `m16n8k16` indexer (`pad next_n*H >= 16` for M5 `H=8` & TP=3) |
| **B (V4.1 — Hot)** | `kernels/attention/mla_dcp_int8_common.cuh` | DS-V4.1 (+ M5 TU dep) | Route `mla_mma_m8n8k4_{rc,rr}` via compat | Native `m16n8k16` BF16/FP16 MLA DCP INT8 (`DCP=1/2/3/4`) |
| **B (V4.1 — Hot)** | `kernels/attention/mla_dcp_int8_p2p.cu` | DS-V4.1 (+ M5 link dep) | Uses `mla_dcp_int8_common.cuh` | Native `m16n8k16` P2P MLA DCP (TP3/TP4) |
| **B (V4.1 — Hot)** | `kernels/spec_decode/v41_markov_5step.cu` | DS-V4.1 DSpark5 | Route `m8n8k4` via compat | Native `m16n8k16.bf16` Markov 5-step head |
| **C (M5 — Hot)** | `kernels/attention/paged_attn_common.cuh` | M5 (`dcp_token_sparse_mqa.cu`) | Route `mma_m8n8k4_{rc,rr}` via compat | Native `m16n8k16` Sparse MQA (`head_dim=256`, `fp8_ds_mla` 528B KV) |
| **C (M5 — Hot)** | `kernels/ssm/gdp_chunk_prefill.cuh` | M5 (`gdp_step.cu`) | Route `gdp_mma_m8n8k4_{rc,rr,cr}` via compat | Native `m16n8k16` WY prefill + fused `R=3` register-state GDP decode |
| **D (TU dep only)** | `attention/mla_indexer_causal.cu`, `moe/moe_router.cu`, `moe/moe_router_generic.cuh`, `moe/skinny_moe_common.cuh`, `moe/skinny_moe_nvfp4.cu`, `moe/skinny_moe_nvfp4_common.cuh`, `norm_quant/hc_common.cuh` | Compile-time TU deps only (7 files) | Route `m8n8k4` through `sm80_mma_compat.cuh` (`lmem == 0B`) | Keep compat (not executed on DS-V4.1 / M5 hot paths) |
| **E (Other models)** | `attention/{dflash2_ctx_attn.cu, qsa_common.cuh, qsa_dense_decode.cu, qsa_prefill.cu, qsa_scorer.cu, qsa_sparse_decode_h1.cu}`, `gemm/fp16_bounded_lm_head.cu`, `moe/{skinny_moe_nvfp4_prefill.cu, skinny_moe_nvfp4_prefill_w13.cuh}`, `norm_quant/hc_dflash2_fused.cu`, `ssm/gdn_chunk_prefill.cu` | Other models only (11 files) | Route `m8n8k4` through `sm80_mma_compat.cuh` (`lmem == 0B`) | Keep compat unless Qwen4/Gemma4/Inkling2 prioritized later |

---

## 3. Rust Workspace (`crates/`) & Verification Gates

- **Crates**: `r80-sys`, `r80-ops`, `r80-plan`, `r80-kv`, `r80-weights`, `r80-vision`, `r80-models`, `r80-engine`, `r80-serve`, `r80-cli`.
- **CPU-Only Gates (`CUDA_VISIBLE_DEVICES=""`)**:
  1. AOT `sm_80` build (`cmake --build build/sm80`), `test_abi_layout`, `test_sm80_mma_compat`.
  2. `cargo fmt --all -- --check`, `cargo clippy --workspace --locked --all-targets -- -D warnings`, `cargo test --workspace --locked`, `cargo build --release --locked --bin r80`.
  3. `bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . build/sm80` and `--check-elf`.
  4. `r80 audit-ptx build/sm80/lib1cat_sm80.so --strict` (`sms=['80']`, `max_lmem == 0B`, `fails=0`).
- **Hardware Sign-Off Gates**:
  - 3× A100 80GB (`TP=3, P2P=1`): CTests, `RingFID_FP32` / 8-bit sum parity, DeepSeek-V4.1-Flash & Mistral 5 Flash greedy parity + Track A/B throughput.
  - 8× CMP 170HX (`TP=4 × PP=2, P2P=0`): `HostShmAllreduce` latency & bit-exactness, end-to-end serving.
