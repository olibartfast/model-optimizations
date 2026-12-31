# Specifications — Incremental Brownfield Adoption

This repository adopts specifications incrementally around the 1–3 hot boundaries identified in the [brownfield inventory](inventory.md), then proves the workflow on the next active change. Do not document the whole system first; capture a boundary's internals only when active work touches it.

## Start here

- [Brownfield inventory](inventory.md) — evidence, inference, assumption labels; sources inspected; hot boundaries and untouched areas.
- [Mission](mission.md) — short, evidence-based purpose and boundaries.
- [Technical stack](tech-stack.md) — stable technical boundaries relevant to active work.
- [Roadmap](roadmap.md) — delivered slice, unfinished work, and incremental capture rule.

## Feature packets and tiers

Choose the smallest tier that covers the risk:

| Tier | When to use | Artifact |
| --- | --- | --- |
| Lightweight | Low ambiguity/risk, single owner, small contained change | Short spec note in the change/PR (intent, do-not-break list, validation) |
| Standard | Moderate ambiguity/risk, handoff, 3–10 steps or shared workflow/docs | Dated packet under `specs/YYYY-MM-DD-<name>/` with `requirements.md`, `plan.md`, `validation.md` |
| High-assurance | High ambiguity/blast radius, many dependent areas, multi-session agent handoff, or invalid-assumption aftermath | Full packet with provenance labels, staged gates, replanning checkpoints, and recorded evidence |

Current active packet:

| Created | Feature | Tier | Status |
| --- | --- | --- | --- |
| 2026-12-31 | [Brownfield spec adoption](2026-12-31-brownfield-spec-adoption/requirements.md) · [plan](2026-12-31-brownfield-spec-adoption/plan.md) · [validation](2026-12-31-brownfield-spec-adoption/validation.md) | Standard | Complete — validation recorded |

## Working rules

1. Inventory claims before drafting a spec; cite the confirming artifact. Use `[Evidence]`, `[Inference]`, or `[Assumption]` labels in reconstructed materials.
2. Capture only stable interfaces and constraints at the hot boundary; leave untouched internals unspecified until a packet touches them.
3. Write validation before execution, trace requirements (`R-n`) to checks, run the checks, and record exact commands, results, dates, and deviations in `validation.md`.
4. Update the packet, roadmap, and any user-facing docs in the same change. Replan when implementation or review reveals a wrong assumption.
5. Do not create packets for speculative roadmap work or trivial fixes; create/add one only for an active change.
6. Methodology selection is recorded per active packet, not as a standing repo-wide document. Keep recommendations proportional: TDD/characterization tests for deterministic code, Demonstration-Driven reference checks when a concrete baseline is clearer, BDD/ADD only when domain behavior or acceptance is disputed, and no heavyweight SDD for untouched code.

## Checks

```bash
python3 scripts/check_registry.py
python3 scripts/check_specs.py
python3 -m unittest discover -s tests -v
```

`scripts/check_specs.py` validates constitution files, dated packet structure, requirement-to-validation traceability, Evidence Log presence, and local Markdown links. Case-study checks remain authoritative for their code.
