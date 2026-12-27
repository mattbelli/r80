# Contributing to r80

Thank you for contributing to **r80** — the pure-Rust 2024 + zero-PyTorch AOT CUDA inference engine for NVIDIA Ampere (`sm_80` / `sm_86`) and Volta (`sm_70`).

Zero tracked Python (`.py`) files or `libtorch` dependencies are allowed in `r80`.

## Required Reading Before Coding

1. **[r80 Architecture Constitution](docs/contributing/architecture.md)** — Mandatory 6-layer acyclic stack, C ABI naming, zero-`unsafe` boundaries, LOC caps, PTX zero-spill (`lmem == 0B`), and operator/model contracts.
2. **[Runtime Acceptance Contract](docs/contributing/development.md#runtime-acceptance-contract)** — Root-cause-driven experiments, bounded numerical tolerances, and Track A/B evidence rules.
3. **[New Model Playbook](NEW_MODEL_PLAYBOOK.md)** — Model-agnostic Ampere/Volta primitives and 3-file adapter recipe.
4. **[Agent Instructions](AGENTS.md)** — Mandatory policy for all AI-assisted contributions.

## Development Environment

### Prerequisites (Linux x86_64 + NVIDIA Ampere SM80 / Volta SM70)

- **CUDA Toolkit**: 12.8 / 12.9 with `nvcc` and `cuobjdump` on `PATH`
- **C/C++ Build Tools**: `cmake >= 3.20`, `ninja-build`, `g++` (C++20)
- **Rust Toolchain**: `1.95.0` (pinned by `rust-toolchain.toml`) with `rustfmt` and `clippy`
- **Optional Linters**: `shellcheck`, `clang-format` (`.clang-format`), `pre-commit`

### Build, Audit & Test Loop

```bash
# 1. Configure & build AOT sm_80 CUDA library + CTests
cmake -S csrc/sm80 -B build/sm80 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build/sm80 -j"$(nproc)"
ctest --test-dir build/sm80 --output-on-failure

# 2. Check Rust formatting, Clippy (-D warnings), unit tests & release binary
export ONECAT_BACKEND=sm80
export ONECAT_SM80_LIB_DIR="$PWD/build/sm80"
cargo fmt --manifest-path crates/Cargo.toml --all -- --check
cargo clippy --manifest-path crates/Cargo.toml --workspace --locked --all-targets -- -D warnings
cargo test --manifest-path crates/Cargo.toml --workspace --locked
cargo build --manifest-path crates/Cargo.toml --release --locked --bin r80

# 3. Run PTX/SASS zero-spill audit (lmem == 0B) & hygiene gate
export LD_LIBRARY_PATH="$PWD/build/sm80:${LD_LIBRARY_PATH:-}"
crates/target/release/r80 audit-ptx build/sm80/lib1cat_sm80.so --strict
bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . build/sm80
bash tools/v2/check_v2_hygiene.sh --check-elf crates/target/release
```

*(For Volta `sm_70`, build `csrc/sm70` into `build/sm70` with `-DCMAKE_CUDA_ARCHITECTURES=70` and `ONECAT_BACKEND=sm70`.)*

## Non-Negotiable Hygiene Gates

Every pull request must satisfy:

- **Source & Leak Hygiene**: `bash tools/v2/check_v2_hygiene.sh --check-source .` (pure C ABI headers, zero Torch/Python, zero hot-path `getenv()`, strict 8-family kernel taxonomy, `EngineConfig <= 25` fields, `extern "C"` confined to `r80-sys`, zero `unsafe` in `models/engine/serve/vision`, file LOC caps, 1:1 C ABI ↔ Rust FFI symbol parity, zero production `.unwrap()/.expect()`, zero internal cluster/NAS leaks, zero `ModelFamily::` branches in `r80-engine`, and strict `r80-ops -> r80-sys` crate DAG).
- **Zero Tracked Python**: `git ls-files '*.py'` must be empty.
- **Shellcheck**: `shellcheck -s bash --severity=error tools/v2/*.sh`.
- **Rust Quality**: `cargo fmt --all -- --check` and `cargo clippy --workspace --locked --all-targets -- -D warnings`.
- **ABI & Silicon Audit**: `test_abi_layout`, `r80-sys` ABI layout tests, ELF `DT_NEEDED` check (`0 libtorch`, `0 libpython`), and `r80 audit-ptx --strict` (`max_lmem == 0B`).

## Pull Requests, DCO & AI Disclosure

- **DCO Sign-Off**: Every commit must certify the [Developer Certificate of Origin](DCO) via `git commit -s` (`Signed-off-by: Name <email>`).
- **AI-Assisted Contributions**: A human submitter must review every changed line, run relevant verification commands, disclose AI assistance in the PR description, and add `Co-authored-by:` commit trailers (see [AGENTS.md](AGENTS.md)).
- **PR Description**: Fill in [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) with exact test commands, Track A (`--no-spec-dynamic`) vs. Track B numbers for performance changes, and explicit unverified scope.
- **Community Standards & Security**: Follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and report security vulnerabilities privately via [SECURITY.md](SECURITY.md).

For fuller onboarding guidance, see [docs/contributing/README.md](docs/contributing/README.md).
