<!-- markdownlint-disable -->
PLEASE FILL IN THE PR DESCRIPTION BELOW BEFORE REQUESTING REVIEW.

## Purpose

- Summary of change & linked issue (`Fixes #...` / `Refs #...`):
- Why this does not duplicate an existing open PR:
- AI assistance disclosure (write `None` or state tools used & confirm human line-by-line review):

## Architecture & Scope

- Affected layers (`L0` runtime / `L1` comm / `L2` SM80-SM70 kernels / `L2.5` sys-ops / `L3` plan-weights-kv-vision-models / `L4` engine / `L5` serve-cli / `docs-ci`):
- Existing family path / `blocks/*` / C ABI reused (and rationale for any new operator or runner):
- Unverified scope or follow-up gaps:

| Path / capability | Format / precision | Conditions (shape, TP/PP, KV codec, graph) | Expected selection / fallback | Evidence (static / unit / ctest / GPU measured) | Unverified scope |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

## Verification & Test Results

> For documentation-only changes, write **N/A — docs/tooling only** for GPU rows and run `bash tools/v2/check_v2_hygiene.sh --check-source .`.

- [ ] `bash tools/v2/check_v2_hygiene.sh --check-source .`
- [ ] `shellcheck -s bash --severity=error tools/v2/*.sh`
- [ ] `cargo fmt --manifest-path crates/Cargo.toml --all -- --check`
- [ ] `cargo clippy --manifest-path crates/Cargo.toml --workspace --locked --all-targets -- -D warnings`
- [ ] `cargo test --manifest-path crates/Cargo.toml --workspace --locked`
- [ ] `ctest --test-dir build/sm80 --output-on-failure` (or `test_abi_layout` on CPU)
- [ ] `r80 audit-ptx build/sm80/lib1cat_sm80.so --strict` (`sms=['80']`, `max_lmem == 0B`)
- [ ] DCO sign-off on all commits (`git commit -s`)

### Benchmark / Quality Evidence (required for runtime or kernel changes)

- Baseline commit SHA vs. PR commit SHA:
- Hardware & clocks (`r80 doctor --json` summary):
- Track A (`--no-spec-dynamic`, fixed-K raw `ms/round`) before -> after:
- Track B (default dynamic) & `r80 verify` / task-quality results:

---
**BEFORE SUBMITTING, PLEASE READ [CONTRIBUTING.md](https://github.com/mattbelli/r80/blob/main/CONTRIBUTING.md) and [docs/contributing/architecture.md](https://github.com/mattbelli/r80/blob/main/docs/contributing/architecture.md).**
