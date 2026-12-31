# Roadmap

Status values: `idea` · `planned` · `in progress` · `done` · `blocked` · `deferred`

This roadmap starts from the [brownfield inventory](inventory.md). Existing case-study measurements predate this specification layer and remain historical records.

## Phase 1 — Brownfield spec adoption at the shared catalog boundary

- Status: `done` — validation evidence in [validation.md](2026-12-31-brownfield-spec-adoption/validation.md).
- Outcome: inventory with provenance labels, minimal evidence-based constitution, a standard active feature packet, and a lightweight spec/link guardrail without documenting untouched internals.
- Proves: specs can be introduced incrementally around the active hot boundary and kept honest by checks.
- Spec: `specs/2026-12-31-brownfield-spec-adoption/`
- Tier: Standard.

## Phase 2 — Project skill-stack alignment

- Status: `done` — validation evidence in [validation.md](2026-12-31-project-skill-stack/validation.md).
- Outcome: selector-based bundle recorded in [skill-stack.md](skill-stack.md); entry docs refactored to a single source of truth for activation/skips, with explicit Gitflow/audit/teamwork/model-selector omissions and triggers.
- Proves: skill selection can be recorded and maintained without installing every skill or documenting untouched systems.
- Spec: `specs/2026-12-31-project-skill-stack/`
- Tier: Standard.

## Phase 3 — RF-DETR dynamic-engine accuracy evaluation

- Status: `planned` — [Evidence] recorded as pending in `case-studies/rfdetr-quantization/rfdetr_quantization/WIP.md` and `registry.yaml`.
- Outcome: COCO `val2017` accuracy for the dynamic-batch INT8 and FP16 TensorRT engines alongside the recorded latency sweep.
- Proves: dynamic-profile latency gains do not silently trade away accuracy.
- Requires a feature packet when started; needs the recorded model/checkpoint, COCO slice, CUDA/TensorRT, and artifact-scoped evidence.

## Phase 4 — RF-DETR PyTorch AO comparison

- Status: `planned` — [Evidence] recorded as pending in `WIP.md`, `README.md`, and `registry.yaml`.
- Outcome: run the same 1,500-image COCO evaluation for PyTorch AO and establish whether its export/accuracy path is comparable.
- Proves: the experimental AO script is validated as a comparison path or documented as unsupported for TensorRT deployment.
- Requires a feature packet when started; needs the recorded environment and evaluation artifacts.

## Phase 5 — YOLO historical measurement rerun

- Status: `planned` — [Evidence] historical metrics and resume commands are in `case-studies/yolo-quantization/yolo_quantization/qat/README.md`; [Assumption] the recorded GPU/data environment is unavailable in this checkout.
- Outcome: rerun one selected fixed-export YOLO measurement and record current-commit evidence separately from historical tables.
- Proves: historical results can be reproduced or deviations are documented.
- Requires a feature packet when started; needs COCO `train2017`/`val2017`, model weights/checkpoints, CUDA/TensorRT, and a scoped benchmark log.

## Incremental capture rule

- [Inference] Do not create separate specs for YOLO quantizer internals, RF-DETR loss/export internals, or script details until a change touches that boundary. When it does, add requirements/plan/validation to that change's dated packet and update this inventory/roadmap.

## Deferred / Revisit

- [ ] Broader detector families — revisit only after a bounded export/evaluation slice proves value.
- [ ] Hosted agent-platform controls — not applicable while this repository has no persistent/multi-agent runtime.
- [ ] Multi-person acceptance or BDD workflows — revisit if multiple maintainers or disputed acceptance criteria appear.

_Revision: 2026-12-31 — added Phase 2 skill-stack alignment; renumbered later phases._
