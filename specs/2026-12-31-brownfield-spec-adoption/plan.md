# Plan — Brownfield Spec Adoption

## Group 1 — Inventory and reconstruct the hot boundary

- [T-1] Scan docs, registry, CI, tests, configs, and recent commits; record hot boundaries and provenance labels in `specs/inventory.md` — Deliverable: evidence-labeled inventory with three boundaries and explicit untouched areas.
- [T-2] Reconstruct short `specs/mission.md`, `specs/tech-stack.md`, and `specs/roadmap.md` from the inventory — Deliverable: minimal constitution plus unfinished-work roadmap.
  - Checks: every substantive claim carries a provenance label; no untouched subsystem internals are specified.

## Group 2 — Define and integrate the active change

- [T-3] Write this standard feature packet (`requirements.md`, `plan.md`, `validation.md`) with tier, scope, decisions, and traceable validation — Deliverable: active packet with `R-n` traceability.
- [T-4] Rewrite `specs/README.md` for incremental brownfield use and update `README.md`, `CONTRIBUTING.md`, and `AGENTS.md` — Deliverable: entry points explain tiers, provenance, active packets, and human/agent boundaries without linking advisory docs.

## Group 3 — Add the lightweight guardrail

- [T-5] Add `scripts/check_specs.py` and `tests/test_specs_checker.py` — Deliverable: deterministic checker for constitution files, dated packet files, requirement-to-validation traceability, Evidence Log, and local Markdown links; tests cover valid and failure cases including ignored code/external links and escaping paths.
- [T-6] Add the spec check and shared lint/test steps to `.github/workflows/code-quality.yml` — Deliverable: CI gate for the new artifacts.

## Group 4 — Verify and integrate

- [T-7] Run all commands in `validation.md`, record results/dates/deviations, and check scope diff — Deliverable: executed Evidence Log; no quantization/metric changes.
- [T-8] Update roadmap status, confirm links/commands, and commit on `master` locally — Deliverable: clean local commit; no push.

## Notes

- This packet replans an earlier broad adoption draft: the broad advisory/audit docs and full-system framing were removed after user feedback. The replan is recorded in `requirements.md` [D-4] and `validation.md` Deviations.
- Validation criteria are executed after the artifacts/checker exist; this is a retrospective brownfield packet for introducing the packet workflow itself, not a claim about pre-existing work.
