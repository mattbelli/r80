# r80 Documentation

**r80** is a pure-Rust 2024 + zero-PyTorch ahead-of-time (AOT) CUDA inference engine for **NVIDIA Ampere (`sm_80` / `sm_86`)** and **Volta (`sm_70`)**. It pairs a single native executable (`r80`) with AOT-compiled CUDA kernel libraries (`lib1cat_sm80.so` / `lib1cat_sm70.so`).

## Documentation Map

### Users & Operators
- **[README](../README.md)** — Quick start, supported models, multi-card profiles, and CLI overview.
- **[Card Profiles](../profiles/README.md)** — Ready-made configurations for A100, CMP 170HX, V100, and heterogeneous `V100 + A100` rigs.
- **[Build & Release Notes](../RELEASE.md)** — Source builds, pre-release verification checklist, and limitations.
- **[Security Policy](../SECURITY.md)** — Private vulnerability reporting, threat model, and API/media hardening.

### Contributors & Kernel/Model Engineers
- **[Contributing Overview](../CONTRIBUTING.md)** & **[Developer Guide](contributing/README.md)** — Local build/test/audit workflow, hygiene gates, DCO sign-off, and AI contribution rules.
- **[Architecture Constitution](contributing/architecture.md)** — 6-layer acyclic stack, C ABI rules, LOC caps, zero-`unsafe`/zero-panic invariants, and operator/model contracts.
- **[Runtime Acceptance Contract](contributing/development.md)** — Root-cause-driven experimentation, bounded numerical tolerances, and Track A/B evidence rules.
- **[New Model Playbook](../NEW_MODEL_PLAYBOOK.md)** & **[SM80 Port Plan](../SM80_PORT_PLAN.md)** — Model-agnostic Ampere primitives and onboarding checklists.
- **[Agent Instructions](../AGENTS.md)** & **[Editing Agent Instructions](contributing/editing-agent-instructions.md)** — Rules for AI-assisted contributions and keeping agent docs lean.
