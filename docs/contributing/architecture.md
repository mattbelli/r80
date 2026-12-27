# r80 Architecture, Operator & Model Engineering Constitution

> Canonical agent & developer contract for the **r80** native inference engine (AOT CUDA `sm_80` / `sm_70` + pure-Rust 2024 `r80` binary).

---

## 1. Six-Layer Acyclic Stack

```text
[L5] crates/r80-cli, r80-serve                (Single binary CLI + Prefix-Aware DP Router; OpenAI /v1/{chat/completions,
       |                                       completions,responses,embeddings}, Anthropic /v1/messages, Tool Calling,
       |                                       Reasoning Parsers, llguidance Grammar, Vision Input, Sleep/Wake, /metrics)
[L4] crates/r80-engine                        (Pure-Phase Continuous Batching + CPU-GPU Async Overlap Scheduler,
       |                                       Adaptive SpecDecode, Single-Node TP & Multi-Node PP, Graph Runner)
[L3] crates/r80-plan, r80-weights,            (Deterministic ExecutionPlan, Pure-Rust HF/GGUF/FITQ/WNA16/ViT .1cw Packer
     r80-kv, r80-vision, r80-models            & Cache, RadixCache + Hybrid Snapshots, Vision Tower,
       |                                       Zero-Unsafe Modular Model Recipes (default <= 800 LOC) + Shared blocks/*)
[L2.5] crates/r80-ops -> r80-sys              (Safe typed GPU/Host/Pinned/P2P wrappers; single-source FFI)
       |  pure C ABI: csrc/sm{80,70}/include/onecat/*.h (layout-checked structs, zero CUDA/Torch headers)
[L2] csrc/sm{80,70}/kernels/{common,gemm,     (AOT sm_80 / sm_70 kernels across 8 capability families; max_lmem == 0B)
       attention,moe,norm_quant,ssm,spec_decode,vision}
       |
[L1] csrc/sm{80,70}/comm/*                    (PCIe TP3 Ring & 8-bit Chain Sums, P2P=0 HostShm, NVLink LL/DirectPush,
       |                                       Multi-Node IB NCCL via dlopen)
[L0] csrc/sm{80,70}/runtime/*                 (DeviceSession, VramPool, PinnedRing, GraphCache, Abort, Trace)
```

Dependencies strictly flow top-down (`L5 -> L4 -> L3 -> L2.5 -> L2/L1/L0`). Never introduce reverse or lateral cyclic imports across layers.

---

## 2. Hard Invariants (CI-Enforced via `tools/v2/check_v2_hygiene.sh` & `r80 audit-ptx`)

1. **Zero Python / PyTorch / Runtime JIT**: Zero `.py` files under `csrc/`, `crates/`, `tools/v2/`, `docker/`, `.github/`; zero `libtorch*`/`libpython*` in `readelf -d` (`DT_NEEDED`).
2. **Capability-Family Kernel Taxonomy**: Every kernel lives under `csrc/sm{80,70}/kernels/<family>/` (`common`, `gemm`, `attention`, `moe`, `norm_quant`, `ssm`, `spec_decode`, `vision`). Never add model-named kernel directories or scattered build scripts.
3. **Generic C ABI Naming & 1:1 FFI Parity**: Never expose model- or shape-prefixed C ABI functions under `csrc/sm{80,70}/include/onecat/`. Every header declaration must match `crates/r80-sys/src/ffi.rs` 1:1.
4. **Single-Source FFI & Zero `unsafe` in Upper Crates**: `extern "C"` lives exclusively in `crates/r80-sys/`. `crates/r80-ops/` wraps raw pointers into typed descriptors (zero `clippy::too_many_arguments` exemptions). `r80-{models,engine,serve,vision}` must contain **zero `unsafe` blocks**.
5. **Cohesive-First Anti-Monolith LOC Caps**:
   - Non-`r80-sys` Rust files: **`<= 800 LOC` default**; genuinely cohesive core state machines / data structures may be allowlisted in `tools/v2/loc_allowlist.txt` up to a **hard ceiling of `1,600 LOC`**.
   - CUDA `.cu` / `.cuh` files under `csrc/sm{80,70}/{kernels,comm}`: **`<= 1,500 LOC`**.
   - Public C ABI headers under `csrc/sm{80,70}/include/onecat/*.h`: **`<= 800 LOC`**.
6. **Zero Panic / Zero Env-Var Zoo**: Zero production `.unwrap()` / `.expect()` across `crates/r80-{kv,weights,vision,plan,models,engine,serve,cli}/src/` (allowed inside `#[cfg(test)]`). Zero `getenv()` in `csrc/sm{80,70}/kernels/`. Runtime knobs flow through `r80-plan::EngineConfig` (**`<= 25` typed fields**).
7. **Compile-Time Silicon Hygiene**: `r80 audit-ptx --strict` requires **`max_lmem == 0B`** (zero local/stack spill, even for allowlisted kernels), and `regs <= 128` outside explicitly allowlisted high-tile kernels.
8. **Dual-Track SpecDecode Benchmarking**:
   - Always benchmark speed regressions on **Track A (`--no-spec-dynamic`, fixed-K raw `ms/round`)** and report **Track B (default dynamic)** separately on real workloads. Never mask verify latency regressions behind high acceptance rates.
9. **Zero Internal Cluster / Host / NAS Leaks**: Never commit hardcoded internal cluster paths, hostnames, private ports, or NAS mount points in tracked code, scripts, Dockerfiles, workflows, or docs.

---

## 3. Operator Development Contract (`csrc/` → `r80-sys` → `r80-ops`)

1. **Reuse First**: Search `csrc/sm{80,70}/include/onecat/ops_*.h` and `csrc/sm{80,70}/kernels/<family>/` before writing a new kernel.
2. **Pure-C Descriptor ABI**: Define a flat POD descriptor struct and C entry point in the matching `ops_*.h` (no CUDA/C++/STL types in headers).
3. **3-Way ABI Layout Lockstep**: Register every new/modified struct in ALL THREE places:
   - `csrc/sm{80,70}/runtime/abi_layout.cpp`
   - `csrc/sm{80,70}/tests/test_abi_layout.cu`
   - `crates/r80-sys/src/abi_layout_tests.rs`
4. **Multi-GPU & CUDA Graph Safety**:
   - Guard EVERY stream-only C ABI entry point with `ScopedDevice(unwrap_stream_device(stream))` so multi-GPU worker threads never launch on the wrong device.
   - Zero `cudaMalloc`, zero host sync, and zero dynamic allocations on graph-captured paths.
   - Any `cublasGemmEx(..., CUBLAS_GEMM_DEFAULT_TENSOR_OP)` must fall back to `CUBLAS_GEMM_DEFAULT` on `CUBLAS_STATUS_NOT_SUPPORTED`.
5. **Safe Rust Binding**: Mirror the C ABI 1:1 in `crates/r80-sys/src/{ffi.rs,lib.rs}`, then expose a safe descriptor wrapper in `crates/r80-ops/src/<family>.rs`.
6. **Silicon & Numerical Verification**: Add a deterministic CTest under `csrc/sm{80,70}/tests/` checking interior + tail shapes, run `ctest`, and pass `r80 audit-ptx --strict` (`lmem == 0B`).

---

## 4. Model Integration Contract (`plan` → `weights` → `models` → `serve`)

1. **Extend Before Forking**: Map new models onto an existing `ModelFamily` whenever possible; only add a new runner module when the forward topology fundamentally differs.
2. **Reuse `crates/r80-models/src/blocks/*`**: Reuse `PagedKvArena`, `StepDeviceStaging`, `UnifiedLmHead`, `GdnPool`, `DFlash2`, `SpecDriver`, `VisionBridge`, `GraphRunner`, and `HostWordTable`.
3. **Audit Full `config.json` & Quant Metadata Up Front**: Inspect raw `config.json`, `hf_quant_config.json`, and `model.safetensors.index.json` before coding.
4. **Pure-Rust Streaming `.1cw` Packer (`r80-weights`)**: Wire detection in `auto_pack/detect.rs`, support TP/PP sharding + `--dedup-replicated`, and add synthetic unit tests.
5. **Serving Parity (`r80-serve`)**: Wire chat template, reasoning parser, and tool parser without adding model-name hacks inside `r80-engine`.
6. **Hardware Sign-Off Gate**:
   - Hygiene gate (`check_v2_hygiene.sh`), `r80 audit-ptx --strict`, `ctest`, `cargo test --workspace`.
   - Greedy parity, KL/quality gate against reference, Track A/B throughput, long-context & prefix-cache checks, tools/vision parity.

---

## 5. Standard Verification Commands

```bash
# 1. SM80 CUDA build & CTests
cmake --build build/sm80 -j"$(nproc)"
ctest --test-dir build/sm80 --output-on-failure

# 2. Rust format, clippy (-D warnings), workspace tests & release binary
ONECAT_BACKEND=sm80 ONECAT_SM80_LIB_DIR="$PWD/build/sm80" \
  cargo fmt --manifest-path crates/Cargo.toml --all -- --check
ONECAT_BACKEND=sm80 ONECAT_SM80_LIB_DIR="$PWD/build/sm80" \
  cargo clippy --manifest-path crates/Cargo.toml --workspace --locked --all-targets -- -D warnings
ONECAT_BACKEND=sm80 ONECAT_SM80_LIB_DIR="$PWD/build/sm80" \
  cargo test --manifest-path crates/Cargo.toml --workspace --locked
ONECAT_BACKEND=sm80 ONECAT_SM80_LIB_DIR="$PWD/build/sm80" \
  cargo build --manifest-path crates/Cargo.toml --release --locked --bin r80

# 3. Compile-time PTX spill audit (lmem == 0B) & hygiene gate
LD_LIBRARY_PATH="$PWD/build/sm80:${LD_LIBRARY_PATH:-}" \
  crates/target/release/r80 audit-ptx --strict build/sm80/lib1cat_sm80.so
bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . build/sm80
```
