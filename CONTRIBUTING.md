# Contributing

Keep each optimization project self-contained under `case-studies/<name>/`. Before editing, read its README and local `AGENTS.md` when present. Follow that case's supported environment, working directory, build, and test commands.

For a new case study, add a README that states the task, supported workflows, evidence scope, and how to reproduce recorded checks. Add local instructions for project-specific changes. Add a registry entry in `registry.yaml`, link each claim to checked-in evidence, and add the case to the root [catalog](README.md). Add CI checks only when they can run reliably without private assets or large datasets.

Keep downloaded checkpoints, datasets, generated engines, and transient run outputs out of Git unless there is a specific reason to track them. Label unrun checks and historical results with their actual scope. Run the registry check and unit tests after changing catalog entries or evidence links.

```bash
python3 scripts/check_registry.py
python3 -m unittest discover -s tests -v
```
