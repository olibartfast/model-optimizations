# Validation — Project Skill-Stack Alignment

## Methodology stack for this active change

- **SDD (standard tier):** this packet records scope, decisions, and traceable requirements for the documentation/workflow refactor.
- **Existing deterministic checks:** `scripts/check_specs.py` validates constitution/packet structure, traceability, Evidence Log presence, and local Markdown links; no production code changes require new TDD cases.
- **Explicitly not adopting:** EDD (no statistical model output/metric changed), BDD/ADD (solo maintainer, acceptance clear), Demonstration-Driven reference (routing docs need no golden fixture), TDD for production code (no code change), and heavyweight SDD for untouched internals.
- **Selector boundary:** `select-project-skill-stack` is advisory; this packet records its output without installing/launching skills or agents.

## Automated Checks

Run from the repository root:

```bash
python3 scripts/check_registry.py
python3 scripts/check_specs.py
python3 -m unittest discover -s tests -v
```

- [x] [R-1] `specs/skill-stack.md` contains classification, ordered start-now bundle, explicit skips/triggers, first move, artifacts/gates, conflicts/revisit rules.
- [x] [R-2] Entry docs link the skill-stack record, contain no conflicting skill-activation guidance, and preserve roles/symlinks/commands.
- [x] [R-3] Active packet, roadmap, and validation evidence are traceable; scope diff is documentation-only with no code/metric changes.

## Manual Checks

- [x] [M-1] Verify every claim in the skill-stack record matches the repo's actual brownfield/trunk/research context and selector guidance; explicit skips are justified by triggers.
- [x] [M-2] Verify duplicate methodology/skill prose was removed or reduced to pointers from `specs/README.md`, `AGENTS.md`, `CONTRIBUTING.md`, and `README.md`.
- [x] [M-3] Verify no skills were installed, no agents/subagents launched, `master` remains trunk, symlinks/roles intact, and only docs/specs changed.

## Evidence Log

| ID | Command/Check | Result | Date | Notes |
|----|---------------|--------|------|-------|
| V-1 | `python3 scripts/check_registry.py` | pass | 2026-12-31 | `Registry check passed: all case paths and evidence links resolve.` |
| V-2 | `python3 scripts/check_specs.py` | pass | 2026-12-31 | `Spec check passed: constitution, feature packets, traceability, and local links resolve.` |
| V-3 | `python3 -m unittest discover -s tests -v` | pass | 2026-12-31 | 19 tests passed (9 registry, 10 spec-checker) |
| M-1 | Skill-stack record review | pass | 2026-12-31 | Brownfield classification, ordered bundle, explicit skips/triggers, and revisit rules recorded |
| M-2 | Documentation deduplication review | pass | 2026-12-31 | Entry docs point to `specs/skill-stack.md`; active packet keeps methodology choice; links resolve |
| M-3 | Scope/git review | pass | 2026-12-31 | Only docs/specs changed; no skill install/agent launch; `master` trunk commit only, no push |

## Deviations

- None. The change is documentation-only and records selector advice without installing or launching skills/agents.

## Definition of Done (integration)

- [x] Every automated/manual check executed, with evidence recorded
- [x] Evidence traced to requirements; deviations documented
- [x] Spec, docs, and roadmap agree — one coherent change
- [x] Durable discoveries propagated to specs/skill-stack and roadmap
