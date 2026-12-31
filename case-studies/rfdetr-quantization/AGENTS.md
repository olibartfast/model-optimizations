# RF-DETR case instructions

Run all commands from `case-studies/rfdetr-quantization/`. `rfdetr_quantization/nvidia_modelopt_rfdetr_qat.py` is the canonical NVIDIA ModelOpt pipeline. The AO script is an experimental comparison. The TensorRT scripts consume generated ONNX/checkpoints and need TensorRT and CUDA for measurements.

Read `README.md` and `rfdetr_quantization/WIP.md` before changing the pipeline or reporting results. The WIP record is from source commit `9b9e00508a5e3f1dcd1d2317d72d4f4627ead056`. Its numbers are historical and raw checkpoints, logs, reports, and engines are not checked in. Keep static batch-1 engine accuracy/latency separate from dynamic-profile latency. Dynamic-profile accuracy has not been measured.

The WIP record describes a local guard in the original environment's ModelOpt Hugging Face plugin because `transformers.modeling_utils.Conv1D` was missing. The original GPU environment's exact package versions are unknown. A recent CPU compatibility check with ModelOpt 0.41.0 and Transformers 5 imported and ran a tiny synthetic PTQ/QAT/ONNX smoke without that guard. The historical environment patch is not included here.

The code computes `PROJECT_ROOT` from its package location. Keep COCO data under this case's `datasets/coco/` root unless you intentionally change the configured paths. Generated files go under this case's `runs/` tree. Do not add datasets, checkpoints, ONNX files, or TensorRT engines to Git.

Before submitting Python changes, run the focused CPU checks and static checks below. GPU measurements are separate and must state the artifact, input shape, batch, runtime, warm-up, repeats, and statistic.

```bash
python -m unittest discover -s tests -v
python -m compileall -q rfdetr_quantization tests
ruff check --select E4,E7,E9,F rfdetr_quantization tests
```
