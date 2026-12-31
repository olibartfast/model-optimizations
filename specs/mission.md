# Mission — Model Optimization Case Studies

[Evidence] This repository records practical optimization work for vision models in self-contained case studies under `case-studies/<name>/`, with implementation, setup, checks, and evidence together (`README.md`, `CONTRIBUTING.md`, `4cedda9`).

## Problem

[Evidence] Optimization results are only meaningful with their artifact, dataset slice, runtime, and hardware context; historical measurements must stay distinguishable from current-commit validation (`registry.yaml`, case README/AGENTS, `WIP.md`).

[Inference] Reconstructing old runs is costly, so checked-in scope labels, reproducible commands, and modest specs are the useful boundary for a small research catalog.

## Audience

[Evidence] The workflow is contributor/maintainer-facing (`CONTRIBUTING.md`, `AGENTS.md`). [Inference] Engineers consuming the case studies need honest evidence scopes and reproducible entry points.

Explicitly not for: hosting datasets/checkpoints, serving models in production, or maintaining a persistent agent platform (`README.md`, `.gitignore`, case instructions).

## Product Promise

[Evidence] A catalog of independent case studies whose recorded claims link to checked-in evidence and whose model-free checks run without private assets or large data (`README.md`, `registry.yaml`, `.github/workflows/code-quality.yml`).

## Success Criteria

- [Evidence] Every registered case is a direct child of `case-studies/` with local `README.md` and `AGENTS.md`, linked from the root catalog and validated by `scripts/check_registry.py`.
- [Evidence] Model-free CI checks compile/lint and exercise case-study CLI paths; shared tests cover catalog behavior.
- [Evidence] Registry status separates historical results from pending checks such as dynamic-engine accuracy and AO comparison.
- [Inference] Active changes can be specified incrementally from checked-in evidence and resumed without relying on a prior chat session.

## Product Principles

- [Evidence] Keep datasets, checkpoints, generated engines, and run outputs out of Git unless a case records a specific reason (`.gitignore`, `CONTRIBUTING.md`, `AGENTS.md`).
- [Evidence] Label unrun checks and historical results with their scope; do not claim current validation from historical notes (`AGENTS.md`, `registry.yaml`).
- [Inference] Capture only stable boundaries touched by active work; leave untouched internals to the packet that first changes them.

## Open Questions

- `[Q-1]` Which historical GPU measurement should be rerun first when a suitable environment is available? Owner: maintainer; see [`roadmap.md`](roadmap.md).

_Revision: 2026-12-31 — reconstructed from checked-in evidence at the shared-catalog adoption boundary; intentionally short and incremental._
