# Requirements — Brownfield Spec Adoption

Spec: `specs/2026-12-31-brownfield-spec-adoption/requirements.md` · Branch: `master` · Roadmap: Phase 1

**Tier: Standard** — this change touches shared workflow, docs, and CI across multiple files with a future-executor handoff, but has no architecture rewrite, production deployment, or hard-to-reverse data change. The packet is therefore required, while a high-assurance staged program is not.

## Goal

Introduce spec-driven development incrementally around the shared case-study catalog/evidence hot boundary, using an evidence-labeled inventory and a minimal constitution, without documenting untouched internals or turning advisory skill recommendations into repository artifacts.

## In Scope

- [R-1] **Evidence inventory:** record the inspected sources, recent history, open-work markers, and 1–3 hot boundaries in `specs/inventory.md`; label every claim as `[Evidence]`, `[Inference]`, or `[Assumption]` and cite confirming artifacts.
- [R-2] **Minimal reconstructed constitution:** provide short evidence-labeled `specs/mission.md`, `specs/tech-stack.md`, and `specs/roadmap.md` covering only stable boundaries relevant to active/near-term work; record unfinished work and explicitly defer untouched subsystem internals.
- [R-3] **Active packet with tier and validation:** use this standard packet for the active change, define traceable requirements/plan/validation before final execution, and record real command evidence and deviations in `validation.md`.
- [R-4] **Brownfield-safe integration and guardrail:** update `README.md`, `CONTRIBUTING.md`, and `AGENTS.md` to point to the incremental spec workflow; add a dependency-free spec/link checker with tests and a CI step. Preserve existing case-study paths, registry behavior, compatibility symlinks, specialist roles, quantization code, and recorded metrics.

## Out of Scope

- Specifying YOLO quantizer/loss/export internals, RF-DETR model/QAT/TensorRT internals, or script implementation details not touched by this active change. Those boundaries are listed in the inventory/roadmap and get packets when active work starts.
- Changing quantization pipelines, tests of production quantization code, recorded metrics, or rerunning GPU benchmarks; committing datasets, checkpoints, engines, or run outputs.
- Committing advisory methodology, teamwork, or agent-platform audit documents. `select-development-methodologies`, `choose-agent-workflow`, and `adapt-ai-assisted-teamwork` produce recommendations, not required repo edits; `audit-agent-platform` applies only if this repository becomes a persistent/multi-agent platform.
- Installing unavailable repo skills, launching subagents, or restructuring Git workflow. The repository uses trunk `master`; no Gitflow/`develop` migration or changelog release is requested.

## Decisions

- [D-1] **Brownfield incremental adoption:** choose the shared catalog/evidence boundary as the active hot boundary; record YOLO and RF-DETR boundaries in the inventory/roadmap without full subsystem specs. Rationale: recent history (`4cedda9`) and active workflow changes concentrate risk here; untouched internals would risk spec rot.
- [D-2] **Standard tier:** use `requirements.md`, `plan.md`, `validation.md`, traceable checks, and recorded evidence; skip high-assurance staging because blast radius is bounded and reversible in local Git history. Rationale: matches the rubric's multi-file shared-workflow/handoff criteria.
- [D-3] **Methodology selection for this change:** SDD standard packet for intent/validation; TDD and characterization-style edge tests for the deterministic spec checker; existing `scripts/check_registry.py` and its tests are the concrete reference pattern for the new checker. No EDD (no statistical model metric changes), no BDD/ADD (single maintainer, acceptance not disputed), and no heavyweight SDD for untouched code.
- [D-4] **Replan from the earlier broad draft:** remove whole-system/advisory docs from the change; retain only inventory-backed specs, the active packet, and the small validation guardrail. Rationale: brownfield adoption should prove value on the next active change instead of documenting the whole repository up front.
- [D-5] **Git convention:** continue trunk-based work on `master` with a local commit; do not push, rewrite shared history, or introduce Gitflow/release automation.

## Constraints

- Preserve existing registry schema, case-study paths, root compatibility symlinks, specialist roles in `AGENTS.md`, and model-free CI behavior.
- New checker/tests use Python 3.12 standard library only and run offline without private assets.
- All local documentation links resolve; existing historical evidence scope labels remain intact.
- Preserve unrelated user work and do not discard dirty work; use isolated worktrees/branches if parallel edits become necessary (not needed for this single-change pass).

## Dependencies and context

- **Evidence:** repository layout, catalog, registry, CI, tests, and case instructions listed in [`specs/inventory.md`](../inventory.md).
- **Evidence:** `git log` recent commits include `4cedda9` (case-study reorganization/RF-DETR merge), `7f185e3`/`ffaf7fc`/`e382a31` (YOLO workflow/export changes), and `9b9e005`/`4d06708` (ruff pin).
- **Inference:** the shared catalog boundary is the best first place to prove spec adoption because active workflow edits and the catalog checker already meet there.
- **Assumption [A-1]:** one maintainer remains accountable; no external consumer depends on undocumented internal boundaries.
- **Assumption [A-2]:** GitHub issue details and GPU artifacts are unavailable in this environment; open work is taken from checked-in WIP/registry/README records.

## Assumptions & Open Questions

- `[Q-1]` Which near-term slice gets the next packet: RF-DETR dynamic-engine accuracy, AO comparison, or YOLO rerun? Owner: maintainer; tracked in [`roadmap.md`](../roadmap.md).
- `[Q-2]` Should future adoption passes import issue-tracker data if accessible? Owner: maintainer; no open issue evidence was available locally.

## Definition of Done (requirements level)

- [x] Every `[R-n]` is implemented or explicitly deferred with a tracked location.
- [x] No In Scope behavior is silently dropped and no Out of Scope work is included.
