# r80 Developer Guide

Welcome to **r80** (`mattbelli/r80`). Active development targets the pure-Rust 2024 + AOT CUDA (`sm_80` / `sm_70`) stack (`crates/` + `csrc/sm80/` + `csrc/sm70/`). Do not introduce Python files (`.py`), `libtorch`, `libpython`, or Triton JIT dependencies.

## 1. Repository Layout

- `csrc/sm{80,70}/include/onecat/` — Pure C99 public C ABI headers (`<= 800 LOC`, zero CUDA/C++/STL/Torch headers).
- `csrc/sm{80,70}/runtime/` — L0 CUDA runtime (`DeviceSession`, `VramPool`, `PinnedRing`, `GraphCache`, `abi_layout.cpp`).
- `csrc/sm{80,70}/comm/` — L1 PCIe/NVLink P2P collectives (`sm80_allreduce.cu`, `sm80_sum8.cu`, `HostShmAllreduce`, NVLink LL/DirectPush) and dynamic-`dlopen` NCCL.
- `csrc/sm{80,70}/kernels/<family>/` — L2 AOT CUDA kernels partitioned across 8 capability families (`common`, `gemm`, `attention`, `moe`, `norm_quant`, `ssm`, `spec_decode`, `vision`; `<= 1,500 LOC/file`, `max_lmem == 0B`).
- `csrc/sm{80,70}/tests/` — CTest silicon & ABI layout suite.
- `crates/` — 10-crate Rust 2024 workspace (`r80-sys` → `r80-ops` → `r80-{plan,kv,weights,vision,models}` → `r80-engine` → `r80-{serve,cli}`).
- `profiles/` — Ready-made card & topology configurations (`run-profile.sh` + `*.conf`).
- `tools/v2/` — Hygiene gate (`check_v2_hygiene.sh`), `sm70 -> sm80` sync helper (`sync_sm80_from_sm70.sh`), and packaging scripts.
- `docker/Dockerfile.v2` — Lean multi-stage CUDA builder & runtime container.

Before writing code, read:
- **[r80 Architecture Constitution](architecture.md)**
- **[Runtime Acceptance Contract](development.md)**
- **[New Model Playbook](../../NEW_MODEL_PLAYBOOK.md)**

## 2. Building & Testing Locally

### Clone & Prerequisites

```bash
git clone https://github.com/mattbelli/r80.git
cd r80
```

Required tools on Linux x86_64 with NVIDIA CUDA Toolkit 12.8 / 12.9:
- `cmake >= 3.20`, `ninja-build`, C++20 compiler (`g++`), `nvcc`, `cuobjdump`
- Rust `1.95.0` (pinned in `rust-toolchain.toml`) with `rustfmt` and `clippy`
- `shellcheck` and `clang-format` (for shell & CUDA formatting)

### Build SM80 CUDA Library & Run CTests

```bash
cmake -S csrc/sm80 -B build/sm80 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build/sm80 -j"$(nproc)"

# Full silicon suite on an Ampere host:
ctest --test-dir build/sm80 --output-on-failure

# CPU-only ABI layout verification (no GPU required):
ctest --test-dir build/sm80 -R test_abi_layout --output-on-failure
```

### Build, Lint & Test Rust Workspace

```bash
export ONECAT_BACKEND=sm80
export ONECAT_SM80_LIB_DIR="$PWD/build/sm80"
cargo fmt --manifest-path crates/Cargo.toml --all -- --check
cargo clippy --manifest-path crates/Cargo.toml --workspace --locked --all-targets -- -D warnings
cargo test --manifest-path crates/Cargo.toml --workspace --locked
cargo build --manifest-path crates/Cargo.toml --release --locked --bin r80
```

### Hygiene & PTX Zero-Spill Audit

```bash
bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . build/sm80
bash tools/v2/check_v2_hygiene.sh --check-elf crates/target/release
shellcheck -s bash --severity=error tools/v2/*.sh
LD_LIBRARY_PATH="$PWD/build/sm80:${LD_LIBRARY_PATH:-}" \
  crates/target/release/r80 audit-ptx build/sm80/lib1cat_sm80.so --strict
```

*(For Volta `sm_70`, build `csrc/sm70` into `build/sm70` with `-DCMAKE_CUDA_ARCHITECTURES=70`, `ONECAT_BACKEND=sm70`, and `ONECAT_SM70_LIB_DIR`.)*
