# Repository-wide agent instructions

This repository is a catalog of self-contained model optimization case studies. Read the root [README](README.md) for the catalog and the selected case study's `README.md` and `AGENTS.md` before changing its code or reporting its results. Case-specific setup and validation commands are authoritative.

For complex development tasks, delegate coordination to the `orchestrator` custom agent. This repository's explicit specialist workflow uses only roles that fit the task:

- `architect` resolves architecture, interfaces, boundaries, and risks.
- `planner` turns the design into bounded tasks with acceptance criteria and checks.
- `worker` implements assigned changes and runs relevant checks.
- `reviewer` independently checks changes and reports actionable findings.

The orchestrator coordinates and integrates results without editing files. Specialists do not delegate. Only workers edit implementation files. Send review findings back to a worker and verify fixes before reporting completion. Parallelize independent tasks, avoid overlapping file ownership, and preserve unrelated user changes. Follow explicit user instructions about delegation and scope.

## Evidence and organization

- Keep each case study as a direct child of `case-studies/<name>/` and keep model-specific choices in that case.
- Keep registry entries in `registry.yaml`; evidence paths are repository-relative and must point to checked-in files.
- Distinguish correctness, task accuracy, export coverage, runtime performance, and integration status. State the scope of each claim, including input, artifact, runtime, hardware, and measurement method when available.
- Mark missing or unrun checks as pending. Historical evidence remains scoped to the run that produced it and does not establish current-commit validation.
- Keep datasets, checkpoints, generated engines, and transient run outputs out of Git unless a case study has a specific reason to track them.
- Run `python3 scripts/check_registry.py` and `python3 -m unittest discover -s tests -v` after changing the catalog or evidence paths. Run the relevant case study checks for code changes.

## Adding a case study

Add the project under `case-studies/<name>/` with a README and local `AGENTS.md` describing supported setup, commands, results, and project-specific practices. Add an honest registry entry with links to checked-in evidence, update the root case catalog, and add focused checks to CI when they can run without private or large data. See [Contributing](CONTRIBUTING.md) for the shared steps.
