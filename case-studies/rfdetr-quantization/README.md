# RF-DETR INT8 quantization

This case studies post-training quantization and feature-distillation QAT for the RF-DETR object detector. It keeps NVIDIA ModelOpt as the deployable Q/DQ path and PyTorch AO as an experimental fake-quant comparison. The first recorded target is `rfdetr-nano` at 384 pixels, evaluated on the first 1,500 images of COCO `val2017`.

## Evidence

The [work-in-progress record](rfdetr_quantization/WIP.md) contains the historical accuracy, export, policy, and TensorRT measurements from source commit `9b9e00508a5e3f1dcd1d2317d72d4f4627ead056`. Those files and metrics have not been rerun as part of this move, and original checkpoints, run reports, ONNX files, and TensorRT engines are not checked in.

The historical static batch-1 broad INT8 engine is close to its FP16 latency baseline and has lower measured COCO AP. A separate dynamic-batch sweep reports latency gains at larger batches. It did not measure dynamic-engine accuracy, so that accuracy question remains open. See the WIP record for exact measurement scope and all policy results.

## Setup

Run commands from this directory. Python 3.12 and a CUDA-enabled PyTorch install are recommended for model runs. Start with the PyTorch build appropriate for the host, then install the case dependencies and ModelOpt. The original ModelOpt setup used the NVIDIA package index and `--no-build-isolation`.

```bash
python3.12 -m venv <venv-dir>
source <venv-dir>/bin/activate
python -m pip install --upgrade pip wheel
python -m pip install 'torch==2.10.0' 'torchvision==0.25.0'
python -m pip install -r configs/requirements.txt
python -m pip install --no-build-isolation \
  --extra-index-url https://pypi.ngc.nvidia.com 'nvidia-modelopt[torch]==0.41.0'
```

PyTorch 2.10.0, torchvision 0.25.0, and ModelOpt 0.41.0 were used for a recent CPU compatibility check, not the historical GPU measurements. That check exercised imports, a tiny synthetic PTQ/QAT step, and ONNX export. ModelOpt deploy APIs have changed in later releases, and later PyTorch releases may remove APIs used by ModelOpt 0.41. RF-DETR requires Transformers 5 or later. The historical WIP record describes a local ModelOpt Hugging Face plugin guard for `Conv1D`, though the original run's exact dependency versions are unknown. ModelOpt 0.41.0 currently imports with Transformers 5 without that guard. The historical local edit is not included here.

Install TensorRT separately when using the engine scripts. The first observed runtime was TensorRT on an RTX 3060 Laptop GPU.

## COCO data

The scripts resolve paths under `datasets/coco/` in this case directory. Provide the COCO 2017 images and annotations in the layout below. The calibration and evaluation commands use `val2017`; QAT defaults to `train2017`.

```text
datasets/coco/
  images/{train2017,val2017}/*.jpg
  annotations/instances_val2017.json
```

For a locally shared dataset, a directory symlink at `datasets/coco` can point to an existing COCO root. Keep datasets out of Git.

## Run the workflows

The NVIDIA ModelOpt script runs FP32 evaluation, PTQ calibration, PTQ evaluation, feature-distillation QAT, QAT evaluation, and ONNX export. It has no model-download-free full run. Use the `--skip-*` and `--eval-limit` flags for a smaller check after setting up the model and dataset.

```bash
python rfdetr_quantization/nvidia_modelopt_rfdetr_qat.py \
  --model rfdetr-nano --calib-size 256 --qat-epochs 6 \
  --qat-images 960 --qat-batch 2 --device 0 --eval-limit 1500
```

Resume QAT from a saved ModelOpt PTQ checkpoint:

```bash
python rfdetr_quantization/nvidia_modelopt_rfdetr_qat.py \
  --model rfdetr-nano --skip-fp32-eval \
  --from-ptq runs/modelopt_qat/rfdetr_nano/rfdetr_nano_ptq.pth \
  --qat-epochs 6 --qat-images 960 --qat-batch 2 --device 0
```

For a PTQ-only run, add `--skip-qat`. Quantization exclusions can be selected with `--quant-policy broad`, `no-dino-mlp-attn`, or `conv-projector-only`. Add `--run-tag NAME` to keep policy outputs separate.

The ModelOpt pipeline exports the quantized artifact. To create the FP32 ONNX baseline used by the static TensorRT benchmark, invoke the canonical exporter directly after loading the FP32 model:

```python
from pathlib import Path
import torch
from rfdetr_quantization.nvidia_modelopt_rfdetr_qat import export_onnx, load_rfdetr

Path("runs/modelopt_qat/rfdetr_nano").mkdir(parents=True, exist_ok=True)
model, imgsz, _ = load_rfdetr("rfdetr-nano", torch.device("cuda:0"))
export_onnx(model, imgsz, torch.device("cuda:0"), Path("runs/modelopt_qat/rfdetr_nano/rfdetr_nano_fp32.onnx"))
```

Use the static TensorRT script with both QAT and FP32 ONNX artifacts:

```bash
python rfdetr_quantization/rfdetr_trt.py \
  --qat-onnx runs/modelopt_qat/rfdetr_nano/rfdetr_nano_qat.onnx \
  --fp32-onnx runs/modelopt_qat/rfdetr_nano/rfdetr_nano_fp32.onnx \
  --eval-limit 1500 --bench-iters 300
```

The dynamic-batch sweep re-exports a Q/DQ graph from the QAT checkpoint and an FP32 graph, builds engines with the requested optimization profile, and measures latency. It does not evaluate dynamic-engine mAP.

```bash
python rfdetr_quantization/rfdetr_batch_sweep.py \
  --qat-ckpt runs/modelopt_qat/rfdetr_nano/rfdetr_nano_qat.pth \
  --model rfdetr-nano --imgsz 384 --batches 1,4,8,16,32 --device 0
```

PyTorch AO fake quant is available for comparison through `rfdetr_quantization/pytorch_ao_rfdetr_qat.py`. Its export is best-effort and was not part of the recorded TensorRT comparison.

## Validation

The model-free checks compile all Python files, lint the package, and exercise each CLI's help path. They do not download model weights, access COCO, or require TensorRT.

```bash
python -m compileall -q rfdetr_quantization tests
ruff check --select E4,E7,E9,F rfdetr_quantization tests
python -m unittest discover -s tests -v
python rfdetr_quantization/nvidia_modelopt_rfdetr_qat.py --help
python rfdetr_quantization/pytorch_ao_rfdetr_qat.py --help
python rfdetr_quantization/rfdetr_batch_sweep.py --help
python rfdetr_quantization/rfdetr_trt.py --help
```

The original GPU metrics require the recorded model versions, checkpoint, COCO image subset, TensorRT build, and RTX 3060 Laptop GPU. Follow [local instructions](AGENTS.md) before changing inference or reporting new measurements.
