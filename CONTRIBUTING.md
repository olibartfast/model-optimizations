# Contributing

Keep each optimization project self-contained under `case-studies/<name>/`. Before editing, read its README and local `AGENTS.md` when present. Follow that case's supported environment, working directory, build, and test commands.

For a new case study, add a README that states the task, supported workflows, evidence scope, and how to reproduce recorded checks. Add local instructions for project-specific changes. Add a registry entry in `registry.yaml`, link each claim to checked-in evidence, and add the case to the root [catalog](README.md). Add CI checks only when they can run reliably without private assets or large datasets.

Keep downloaded checkpoints, datasets, generated engines, and transient run outputs out of Git unless there is a specific reason to track them. Label unrun checks and historical results with their actual scope. Run the registry check, spec check, and unit tests after changing catalog entries, specifications, or evidence links.

## Incremental brownfield specifications

This repository adopts specs incrementally around hot boundaries identified in [specs/inventory.md](specs/inventory.md). Do not write a full-system spec for untouched code. Read [specs/README.md](specs/README.md) for the tiers and workflow:

- **Lightweight:** small, low-risk contained change; short spec note in the change with intent, do-not-break list, and validation.
- **Standard:** multi-file/shared-workflow change or handoff; dated packet under `specs/YYYY-MM-DD-<name>/` with `requirements.md`, `plan.md`, `validation.md`.
- **High-assurance:** high ambiguity/blast radius or multi-session/multi-area handoff; full packet with provenance labels, staged gates, and replanning checkpoints.

Label reconstructed claims `[Evidence]`, `[Inference]`, or `[Assumption]` and cite their source. Define validation before implementation, trace requirements to checks, and record exact commands/results/dates. Update packet, inventory, roadmap, and docs in the same change. Trivial typo/mechanical fixes need no packet.

Select methodology proportionally: TDD/characterization tests before refactoring deterministic/legacy code; Demonstration-Driven reference checks when a golden/reference output is clearer; BDD for shared domain behavior; ADD/ATDD when acceptance is disputed; Eval/benchmark evidence with explicit scope for statistical model claims; do not use exact-match assertions for statistical output or heavyweight SDD for untouched code.

## AI-assisted contributions

Human maintainers approve specifications, shared validation/CI changes, merges, pushes, external side effects, and published results. Agents work within a recorded scope, preserve unrelated/dirty work, use isolated branches/worktrees for parallel edits when practical, and must not weaken checks or expose credentials. The repository keeps its trunk-based `master` convention; see [AGENTS.md](AGENTS.md).

## Validation

```bash
python3 scripts/check_registry.py
python3 scripts/check_specs.py
python3 -m unittest discover -s tests -v
```

Run the relevant case-study checks for code changes in that case.
