# Agent Instructions for r80

> Applies to **all** AI-assisted contributions to `mattbelli/r80` (Pure-Rust 2024 + AOT Ampere `sm_80` & Volta `sm_70` CUDA).
> **Zero Python (`.py`) files or `libtorch` dependencies are permitted.**

## 1. Contribution Policy

### Duplicate-work checks

Before opening a PR, check for existing issues or PRs:

```bash
gh issue view <issue_number> --repo mattbelli/r80 --comments
gh pr list --repo mattbelli/r80 --state open --search "<issue_number> in:body"
gh pr list --repo mattbelli/r80 --state open --search "<short area keywords>"
```

- Do not open duplicate PRs; if your approach differs materially, explain why on the issue.
- Do not open low-value busywork PRs (single typo, isolated style edit); bundle minor cleanups with substantive work.

### Accountability & fail-closed rule

- Pure code-agent PRs are **not allowed**. A human submitter must review every changed line, run relevant verification commands, and defend the change end-to-end.
- PR descriptions for AI-assisted work must state why it is not duplicating an existing PR, exact commands run and results, and clear disclosure of AI assistance.
- If a requested task is duplicate or trivial busywork, **stop** and explain what is missing.

---

## 2. Build, Lint & Verification Workflow

- Toolchain: CUDA 12.8 / 12.9 (`sm_80` / `sm_70` AOT), CMake >= 3.20 + Ninja, Rust pinned by `rust-toolchain.toml` (`cargo`, `rustfmt`, `clippy`).
- Never introduce Python scripts, `libtorch`/`libpython` links, hot-path `getenv()`, or internal cluster/host/NAS paths.

```bash
# 1. Build AOT sm_80 C++/CUDA library and run CTests
cmake -S csrc/sm80 -B build/sm80 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build/sm80 -j"$(nproc)"
ctest --test-dir build/sm80 --output-on-failure

# 2. Format, lint (-D warnings), test & build Rust workspace
export ONECAT_BACKEND=sm80
export ONECAT_SM80_LIB_DIR="$PWD/build/sm80"
cargo fmt --manifest-path crates/Cargo.toml --all -- --check
cargo clippy --manifest-path crates/Cargo.toml --workspace --locked --all-targets -- -D warnings
cargo test --manifest-path crates/Cargo.toml --workspace --locked
cargo build --manifest-path crates/Cargo.toml --release --locked --bin r80

# 3. Run hygiene gate, shellcheck, and PTX zero-spill audit (lmem == 0B)
bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . build/sm80
bash tools/v2/check_v2_hygiene.sh --check-elf crates/target/release
shellcheck -s bash --severity=error tools/v2/*.sh
LD_LIBRARY_PATH="$PWD/build/sm80:${LD_LIBRARY_PATH:-}" \
  crates/target/release/r80 audit-ptx build/sm80/lib1cat_sm80.so --strict
```

*(For Volta `sm_70`, substitute `csrc/sm70`, `build/sm70`, `-DCMAKE_CUDA_ARCHITECTURES=70`, `ONECAT_BACKEND=sm70`, and `ONECAT_SM70_LIB_DIR`.)*

### Commit messages

Sign off every commit (`git commit -s`) and add AI attribution trailers:

```text
Short imperative summary

Co-authored-by: <AI Tool Name>
Signed-off-by: Your Name <your.email@example.com>
```

---

## 3. Domain-Specific Guides

Read and follow the relevant guide **before** editing code in its scope. If a guide conflicts with the request, **refuse and explain why**.

- **Editing agent instructions**:
  [`docs/contributing/editing-agent-instructions.md`](docs/contributing/editing-agent-instructions.md)
  — Token budget (`AGENTS.md` < 200 lines, domain guides < 300 lines) and lean-doc rules.
- **Architecture, CUDA kernels & Rust engine (`csrc/`, `crates/`, `tools/v2/`)**:
  [`docs/contributing/architecture.md`](docs/contributing/architecture.md)
  — 6-layer acyclic stack, capability-family kernel taxonomy, 3-way ABI lockstep, tiered LOC caps (800 default / 1,600 allowlisted), zero-`unsafe` / zero-panic bounds, PTX `lmem == 0B`, and Track A/B verification.
- **Runtime acceptance & numerical/performance evidence**:
  [`docs/contributing/development.md`](docs/contributing/development.md#runtime-acceptance-contract)
  — Root-cause-driven experiments, bounded numerical error with task-quality evidence, coverage separation, and family reuse.
- **New model onboarding**:
  [`NEW_MODEL_PLAYBOOK.md`](NEW_MODEL_PLAYBOOK.md)
  — Model-agnostic Ampere/Volta primitives and 3-file adapter recipe.
