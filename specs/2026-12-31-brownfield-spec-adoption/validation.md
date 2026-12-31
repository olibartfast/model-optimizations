# Validation — Brownfield Spec Adoption

## Methodology stack for this active change

Selected per `select-development-methodologies` (advisory; recorded here, not as a standing repo document):

- **SDD (standard tier):** this packet records scope, decisions, and traceable requirements for the active shared-workflow change.
- **TDD / deterministic checks:** the new spec/link checker is tested with valid, missing, malformed, untraceable, and link-escape cases.
- **Reference pattern:** existing `scripts/check_registry.py` + `tests/test_registry.py` serve as the concrete reference for a dependency-free catalog-style validator; no separate golden-output demonstration is needed for this deterministic documentation/checker change.
- **Explicitly not adopting:** EDD (no statistical model output/metric changed), BDD/ADD (single maintainer; acceptance not disputed), PDD (not durable), and heavyweight SDD for untouched YOLO/RF-DETR internals.

## Automated Checks

Run from the repository root:

```bash
python3 scripts/check_registry.py
python3 scripts/check_specs.py
python3 -m unittest discover -s tests -v
```

Static and case-study model-free checks (use CI-pinned `ruff==0.15.12`):

```bash
ruff check scripts tests
ruff check case-studies/yolo-quantization/yolo_quantization case-studies/yolo-quantization/tests
ruff check --select E4,E7,E9,F case-studies/rfdetr-quantization/rfdetr_quantization case-studies/rfdetr-quantization/tests
```

- [x] [R-1] Inventory exists, cites sources/commits, labels every claim Evidence/Inference/Assumption, and names three hot boundaries plus untouched areas.
- [x] [R-2] Constitution files are short/evidence-labeled; roadmap records open work and defers untouched internals.
- [x] [R-3] Active packet has Standard tier, traceable `R-n` validation, executed Evidence Log, and documented deviations.
- [x] [R-4] Entry docs/spec index link correctly; checker/tests/CI pass; existing registry/case checks, symlinks, roles, code, and metrics are preserved.

## Manual Checks

- [x] [M-1] Verify `specs/inventory.md` cites checked-in artifacts/commits and distinguishes evidence, inference, and assumptions; no whole-system spec inventory is claimed.
- [x] [M-2] Verify only the shared catalog boundary is fully specified; YOLO/RF-DETR internals are explicitly left to future active packets.
- [x] [M-3] Verify README/CONTRIBUTING/AGENTS links resolve, advisory/teamwork/audit docs are absent, specialist roles and compatibility symlinks remain intact.
- [x] [M-4] Inspect `git status`/diff: only specs/docs/instructions, checker/tests, and CI changed; local trunk commit only, no push.

## Evidence Log

| ID | Command/Check | Result | Date | Notes |
|----|---------------|--------|------|-------|
| V-1 | `python3 scripts/check_registry.py` | pass | 2026-12-31 | `Registry check passed: all case paths and evidence links resolve.` |
| V-2 | `python3 scripts/check_specs.py` | pass | 2026-12-31 | `Spec check passed: constitution, feature packets, traceability, and local links resolve.` |
| V-3 | `python3 -m unittest discover -s tests -v` | pass | 2026-12-31 | 19 tests passed (9 registry, 10 spec-checker) |
| V-4 | `ruff check scripts tests` + case lint commands | pass | 2026-12-31 | Run with CI-pinned `ruff 0.15.12`; shared and both case-study lint commands passed |
| V-5 | Case-study model-free tests | pass | 2026-12-31 | YOLO: 59 passed, 2 warnings; RF-DETR: 2 tests OK |
| M-1 | Inventory provenance/deliverable review | pass | 2026-12-31 | Evidence/inference/assumption labels and citations; open issues unavailable locally noted |
| M-2 | Boundary scope review | pass | 2026-12-31 | Shared catalog boundary active; YOLO/RF-DETR internals explicitly deferred |
| M-3 | Entry-point and repo-shape review | pass | 2026-12-31 | Links resolve; advisory docs absent; specialist roles and symlinks preserved |
| M-4 | Scope diff/git convention review | pass | 2026-12-31 | Only specs/docs/instructions, checker/tests, and CI changed; local `master` commit, no push |

## Deviations

- Replanned after user feedback: the earlier broad draft had whole-system constitution/practice/teamwork/audit docs. This packet supersedes it with brownfield incremental adoption, evidence/inference/assumption labels, and only the active shared-catalog packet; advisory skill outputs remain recommendations.
- No open issue-tracker export or GPU artifacts were available in this environment; open work comes from checked-in WIP/registry/README records.
- This is a retrospective brownfield packet for introducing specs; it does not claim validation-before-code for historical work or benchmarks.

## Definition of Done (integration)

- [x] Every automated/manual check executed, with evidence recorded
- [x] Evidence traced to requirements; deviations documented
- [x] Spec, code/checks, roadmap, and entry-point docs agree — one coherent change
- [x] Durable discoveries propagated to inventory/constitution/roadmap
