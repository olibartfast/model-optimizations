# Brownfield Inventory — 2026-12-31

This inventory records the current repository truth before incremental specification. Claims are labeled:

- **Evidence:** directly observed in a checked-in file, test, command, or commit.
- **Inference:** derived from evidence and plausible, but not independently confirmed.
- **Assumption:** accepted without evidence, usually about future use or an unavailable environment.

The whole repository was scanned cheaply to find hot boundaries. Detailed specs are captured only for stable boundaries that active or near-term work touches; internal algorithms of untouched code are deliberately left unspecified.

## Sources inspected

- **Documentation and workflow:** [`README.md`](../README.md), [`CONTRIBUTING.md`](../CONTRIBUTING.md), [`AGENTS.md`](../AGENTS.md), [`registry.yaml`](../registry.yaml), [`.github/workflows/code-quality.yml`](../.github/workflows/code-quality.yml), and both case-study `README.md`/`AGENTS.md` files.
- **Evidence records:** [`case-studies/yolo-quantization/yolo_quantization/qat/README.md`](../case-studies/yolo-quantization/yolo_quantization/qat/README.md) and [`case-studies/rfdetr-quantization/rfdetr_quantization/WIP.md`](../case-studies/rfdetr-quantization/rfdetr_quantization/WIP.md).
- **Code, tests, and configuration:** [`scripts/check_registry.py`](../scripts/check_registry.py), [`tests/test_registry.py`](../tests/test_registry.py), case-study tests, requirement files, and root compatibility symlinks.
- **Recent history:** `git log` shows `4cedda9` (case-study reorganization and RF-DETR merge), `9b9e005`/`4d06708` (ruff pin), `7f185e3` (keep INT8 PTQ/QAT), `ffaf7fc` (YOLO26 speed recipe), and `e382a31` (ModelOpt INT8 export fix).
- **Open-work markers:** no tracked `TODO`, `FIXME`, or `HACK` markers were found in the scanned source; open items are recorded in the RF-DETR `WIP.md`, `registry.yaml`, and case README/AGENTS notes.

## Hot boundary 1 — Shared case-study catalog and evidence contract (active)

**Why hot:** `4cedda9` reorganized both cases under `case-studies/` and this active change touches the shared workflow and catalog checks. Future edits likely touch the root catalog, registry, CI, or case-study entry points.

**Stable interfaces and invariants:**

- `[Evidence]` Each registered case is a direct child of `case-studies/<name>/` with `README.md` and `AGENTS.md`; the root `README.md` links each registered path (`scripts/check_registry.py` and `tests/test_registry.py`).
- `[Evidence]` `registry.yaml` is JSON-compatible YAML with `version: 1`, a non-empty `models` list, and categories `contract`, `correctness`, `export`, `performance`, `integration`. Evidence paths are repository-relative checked-in files; `not-assessed`, `not-recorded`, and `pending` may have empty evidence (`scripts/check_registry.py`, `registry.yaml`).
- `[Evidence]` Current case-study status labels distinguish historical recorded metrics from pending dynamic-engine/AO accuracy (`registry.yaml`).
- `[Evidence]` Shared CI runs registry validation, the new spec/link check, shared lint, and shared tests; YOLO and RF-DETR run model-free lint/compile/CLI checks (`.github/workflows/code-quality.yml`).
- `[Inference]` Catalog/evidence changes are coupled to `scripts/check_registry.py`, `tests/test_registry.py`, `README.md`, and CI; validating them together catches drift without private data.
- `[Assumption]` A single maintainer remains accountable and no external consumer depends on undocumented internal schema details.

**Not captured here:** quantization algorithm internals, script implementation details, or case-specific numerical recipes. Capture them only in a packet when an active change touches those boundaries.

## Hot boundary 2 — YOLO command/path and evidence boundary

**Why hot:** Recent commits changed pipeline layout, recipes, export behavior, and moved paths into the case-study directory while keeping root compatibility links (`4cedda9`, `7f185e3`, `ffaf7fc`, `e382a31`).

**Stable interfaces and invariants:**

- `[Evidence]` Canonical YOLO work runs from `case-studies/yolo-quantization/`; root `configs/`, `scripts/`, and `yolo_quantization` are compatibility symlinks to the case, and root-invoked scripts keep root-level `datasets/`/`runs/` behavior (`AGENTS.md`, `case-studies/yolo-quantization/AGENTS.md`, `case-studies/yolo-quantization/README.md`, `git ls-files -s`).
- `[Evidence]` Canonical entry points are `yolo_quantization/qat/nvidia_modelopt_yolo_qat.py` and `yolo_quantization/ptq/nvidia_modelopt_yolo.py`; `pytorch_ao_yolo_qat.py` is a comparison path (`case-studies/yolo-quantization/AGENTS.md`).
- `[Evidence]` Recorded COCO/TensorRT metrics in `yolo_quantization/qat/README.md` are historical; generated checkpoints/engines/run outputs are not checked in and are ignored by Git (`.gitignore`, case README/AGENTS).
- `[Evidence]` Existing model-free helper tests cover PTQ/QAT/AO helpers and shell/venv path configuration (`case-studies/yolo-quantization/tests/`).
- `[Inference]` The root/case working-directory distinction and command examples are drift-prone after the move; changes touching entry points or install layout should update the case README/AGENTS and corresponding tests.
- `[Assumption]` Future YOLO work keeps both case-local commands and root compatibility invocations working unless an explicit packet changes that boundary.

**Not captured here:** quantizer implementation, loss functions, export internals, and experimental recipes. A future YOLO change creates or updates its own packet.

## Hot boundary 3 — RF-DETR model/export evidence boundary

**Why hot:** `feature/rfdetr-quant` was recently merged (`4cedda9`), its evidence is historical from `9b9e005`, and its open accuracy/export questions are ready for follow-up work.

**Stable interfaces and invariants:**

- `[Evidence]` `rfdetr_quantization/nvidia_modelopt_rfdetr_qat.py` is the canonical ModelOpt pipeline; `pytorch_ao_rfdetr_qat.py` is an experimental comparison (`case-studies/rfdetr-quantization/AGENTS.md`, `README.md`).
- `[Evidence]` The WIP record is preserved from source commit `9b9e00508a5e3f1dcd1d2317d72d4f4627ead056`; checkpoints, reports, ONNX files, and engines are not checked in (`WIP.md`, `AGENTS.md`).
- `[Evidence]` Static batch-1 accuracy/latency is separate from dynamic-profile latency; dynamic-engine accuracy has not been measured, and PyTorch AO accuracy/export remains pending (`WIP.md`, `registry.yaml`).
- `[Evidence]` Model-free tests exercise CLI help and imported project paths (`case-studies/rfdetr-quantization/tests/test_cli_help.py`).
- `[Inference]` The next likely RF-DETR active slices are dynamic-engine accuracy evaluation or the PyTorch AO comparison; either needs a packet with a concrete GPU/data environment and artifact scope.
- `[Assumption]` Original GPU artifacts, datasets, and exact historical dependency environment are unavailable in this checkout.

**Not captured here:** transformer/backbone internals, QAT loss details, TensorRT builder implementation, or historical metric values beyond the linked evidence record.

## Open questions

- `[Q-1]` Which hot boundary gets the next active feature packet: RF-DETR dynamic-engine accuracy or YOLO historical rerun? Owner: maintainer; tracked in [`roadmap.md`](roadmap.md).
- `[Q-2]` Should the issue tracker be exported into the inventory in future adoption passes? No open issue evidence was available locally; owner: maintainer.

_Revision: 2026-12-31 — first brownfield inventory; scoped to the three hot boundaries above._
