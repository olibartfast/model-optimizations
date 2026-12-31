# Tech Stack — Model Optimization Case Studies

## Fixed (stable boundaries touched by current work)

- [Evidence] **Runtime/scripts:** Python 3.12 in CI and CI-pinned `ruff==0.15.12`; Bash setup/benchmark scripts (`.github/workflows/code-quality.yml`, `scripts/*.sh`, case `scripts/*.sh`).
- [Evidence] **Layout:** each case is a direct child of `case-studies/<name>/` with `README.md` and `AGENTS.md`; root catalog links every registered case; root YOLO `configs/`, `scripts/`, and `yolo_quantization` paths are compatibility symlinks (`scripts/check_registry.py`, `README.md`, `4cedda9`).
- [Evidence] **Registry:** `registry.yaml` is valid JSON-compatible YAML, version `1`, with `models` entries containing `contract`, `correctness`, `export`, `performance`, and `integration` status/evidence; evidence paths are checked-in repository-relative files (`scripts/check_registry.py`, `tests/test_registry.py`).
- [Evidence] **Checks:** shared tests run with `python3 -m unittest discover -s tests -v`; spec/link check runs with `python3 scripts/check_specs.py`; YOLO uses `pytest` helper tests; RF-DETR uses model-free `unittest` CLI/path tests; CI runs these without GPU/private data (`.github/workflows/code-quality.yml`, case tests).
- [Evidence] **Ignored artifacts:** datasets, checkpoints, ONNX files, TensorRT engines, run outputs, and virtualenvs are ignored by Git (`.gitignore`).
- [Evidence] **Git convention:** the repository uses a single trunk branch `master`; merged feature history exists only as remote branch refs, with no `develop` branch or Gitflow config (`git branch -a`).

## Preferred (follow unless a recorded reason says otherwise)

- [Inference] Keep model-free checks first on CPU; run GPU measurements separately and record artifact, input shape, batch, runtime, warm-up, repeats, statistic, and hardware in the case evidence record.
- [Evidence] Keep canonical pipelines under their case study; use thin wrappers or root compatibility links rather than duplicate runnable scripts (`case-studies/yolo-quantization/AGENTS.md`, `case-studies/rfdetr-quantization/AGENTS.md`).
- [Inference] Capture specs only around active hot boundaries; use a lightweight note/PR validation for small changes and a dated standard packet for multi-file/shared workflow changes.

## Open (decide per feature, record the decision)

- [Assumption] Reproducible current-commit GPU environment for historical YOLO/RF-DETR metrics is not available in this checkout; decide per rerun packet.
- [Inference] Whether additional detector families or further RF-DETR quantization slices are worth adopting follows roadmap evidence.

## Explicit Non-Choices

- [Evidence] No datasets, checkpoints, ONNX files, TensorRT engines, or transient outputs in Git (`CONTRIBUTING.md`, `.gitignore`).
- [Evidence] No duplicate pipeline implementations under `examples/` or root paths; root entries remain compatibility links (`case-studies/yolo-quantization/AGENTS.md`).
- [Inference] No full-system spec dump or advisory-only practice/audit documents in the repository; recommendations stay with the active change or packet.
- [Inference] No heavyweight SDD packet for typos/one-line mechanical changes; no EDD for deterministic helper code; no exact-match assertions for statistical model quality.

## Constraints (cross-feature)

- [Evidence] Historical results stay scoped to their logged artifacts, data, runtime, and hardware; they do not establish current-commit validation (`AGENTS.md`, case README/WIP).
- [Evidence] CI must run without private assets or large datasets (`.github/workflows/code-quality.yml`, `CONTRIBUTING.md`).
- [Inference] Changes to shared catalog/evidence contracts require the relevant checks and maintainer review before merge.

## Open Questions

- `[Q-1]` Should `registry.yaml` later record spec/validation status? Owner: maintainer; not needed for the current incremental adoption.

_Revision: 2026-12-31 — captured only stable boundaries relevant to the active shared-catalog adoption._
