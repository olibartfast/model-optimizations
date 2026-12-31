# Model Optimization Case Studies

This repository records practical optimization work for vision models. Each case study keeps its implementation, setup, checks, and evidence together. Results are scoped to the artifacts, data, runtime, and hardware stated in their records.

## Case studies

| Case study | Task | Current evidence |
| --- | --- | --- |
| [YOLO INT8 quantization](case-studies/yolo-quantization/) | PTQ and QAT for Ultralytics detection models, with NVIDIA ModelOpt and PyTorch AO paths | Historical COCO `val2017` accuracy and TensorRT batch-1 measurements for `yolo11s` and `yolo26s` are summarized in the [experiment record](case-studies/yolo-quantization/yolo_quantization/qat/README.md). On the recorded RTX 3060 Laptop GPU, `yolo11s` INT8 improved throughput with an accuracy drop, while `yolo26s` retained accuracy and ran slower than FP16. |
| [RF-DETR quantization](case-studies/rfdetr-quantization/) | Static and dynamic INT8 inference for RF-DETR object detection | The [work-in-progress record](case-studies/rfdetr-quantization/rfdetr_quantization/WIP.md) reports static batch-1 latency near FP16 and separate dynamic-profile latency gains at larger batches. Dynamic-engine accuracy has not been measured. |

Each case study has its own implementation, commands, results, and validation guidance. Start with its README and local instructions. The [registry](registry.yaml) tracks evidence status for each task. [Contributing](CONTRIBUTING.md) explains how to add a case study.

## Specifications

Specs are adopted incrementally around the hot boundaries in the [brownfield inventory](specs/inventory.md), not as whole-system documentation. Start with [specs/README.md](specs/README.md) for tiers and workflow, the [project skill stack](specs/skill-stack.md) for selected skills and explicit skips, then the [mission](specs/mission.md), [tech stack](specs/tech-stack.md), [roadmap](specs/roadmap.md), and active feature packets.

Shared catalog, specification, and evidence checks run with:

```bash
python3 scripts/check_registry.py
python3 scripts/check_specs.py
python3 -m unittest discover -s tests -v
```

## License

This repository is licensed under the [MIT License](LICENSE).
