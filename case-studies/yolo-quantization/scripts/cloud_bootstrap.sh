#!/bin/bash
# One-shot bootstrap for Colab / RunPod / AWS GPU instances.
#
# Idempotent — re-runs are safe:
#   1. clone the repo (or `git pull` if already cloned),
#   2. create/refresh your Python 3.12 venv via run_venv.sh,
#   3. fetch + extract COCO 2017 into datasets/coco/ via download_coco_dataset.sh,
#   4. verify the import chain that the QAT/PTQ pipeline depends on.
#
# Designed to be runnable from a single Colab cell:
#   !bash <(curl -fsSL <raw-url>/case-studies/yolo-quantization/scripts/cloud_bootstrap.sh)
#
# Or after cloning manually:
#   bash scripts/cloud_bootstrap.sh
#
# Environment overrides:
#   REPO_URL        git URL to clone (default: https://github.com/olibartfast/model-optimizations.git)
#   REPO_DIR        target dir name (default: model-optimizations)
#   BRANCH          branch/tag/sha to check out (default: master)
#   SKIP_VENV=1     skip running run_venv.sh
#   SKIP_DATASET=1  skip COCO download (e.g. if already mounted)
#   SKIP_VERIFY=1   skip the final import sanity check
#   QUANTIZATION_VENV=<venv-dir>
#                   venv directory to create/use (required unless SKIP_VENV=1
#                   and SKIP_VERIFY=1)

set -e

REPO_URL="${REPO_URL:-https://github.com/olibartfast/model-optimizations.git}"
SCRIPT_PATH="${BASH_SOURCE[0]}"
if command -v readlink >/dev/null 2>&1 && [ -f "$SCRIPT_PATH" ]; then
    SCRIPT_PATH="$(readlink -f "$SCRIPT_PATH")"
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" 2>/dev/null && pwd || true)"
LOCAL_CHECKOUT=0
if [ -z "${REPO_DIR:-}" ] && [ -f "$SCRIPT_DIR/../yolo_quantization/qat/nvidia_modelopt_yolo_qat.py" ]; then
    REPO_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
    LOCAL_CHECKOUT=1
else
    REPO_DIR="${REPO_DIR:-model-optimizations}"
fi
BRANCH="${BRANCH:-master}"
QUANTIZATION_VENV="${QUANTIZATION_VENV:-}"

echo "=== Cloud bootstrap for model-optimizations ==="
case "$REPO_DIR" in
    /*) REPO_DISPLAY="$REPO_DIR" ;;
    *)  REPO_DISPLAY="$(pwd)/$REPO_DIR" ;;
esac
echo "    repo:   $REPO_URL"
echo "    branch: $BRANCH"
echo "    dir:    $REPO_DIR (absolute: $REPO_DISPLAY)"
echo

# ---- 1. Clone or update ----------------------------------------------------
if [ -d "$REPO_DIR/.git" ]; then
    if [ "$LOCAL_CHECKOUT" = "1" ]; then
        echo "[1/4] Using the current checkout without updating it."
    else
        echo "[1/4] Repo already present; pulling latest on $BRANCH ..."
        git -C "$REPO_DIR" fetch --quiet origin "$BRANCH"
        git -C "$REPO_DIR" checkout --quiet "$BRANCH"
        git -C "$REPO_DIR" reset --hard --quiet "origin/$BRANCH"
    fi
elif [ -d "$REPO_DIR" ] && [ -f "$REPO_DIR/yolo_quantization/qat/nvidia_modelopt_yolo_qat.py" ]; then
    echo "[1/4] Existing checkout (no .git); skipping clone."
else
    echo "[1/4] Cloning $REPO_URL ..."
    git clone --branch "$BRANCH" "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"
REPO_ROOT="$(pwd)"
if [ -d "$REPO_ROOT/case-studies/yolo-quantization" ]; then
    PROJECT_ROOT="$REPO_ROOT/case-studies/yolo-quantization"
else
    PROJECT_ROOT="$REPO_ROOT"
fi
cd "$PROJECT_ROOT"
echo "    -> at commit $(git rev-parse --short HEAD 2>/dev/null || echo '?')"
echo

# ---- 2. Python 3.12 check --------------------------------------------------
if ! command -v python3.12 >/dev/null 2>&1; then
    cat <<'EOF' >&2
ERROR: python3.12 not found on PATH.

Options:
  - Colab: switch runtime to a Python 3.12 image (Runtime > Change runtime type),
    or `apt install -y python3.12 python3.12-venv python3.12-dev`.
  - RunPod / AWS: use a Deadsnakes PPA install
    (see docs/readme_python3.12_on_old_ubuntu_version.md).
EOF
    exit 2
fi

# ---- 3. Bootstrap venv -----------------------------------------------------
if [ "${SKIP_VENV:-0}" = "1" ]; then
    echo "[2/4] SKIP_VENV=1, skipping run_venv.sh"
else
    : "${QUANTIZATION_VENV:?Set QUANTIZATION_VENV=<venv-dir> before bootstrapping the venv.}"
    export QUANTIZATION_VENV
    echo "[2/4] Bootstrapping $QUANTIZATION_VENV via scripts/run_venv.sh ..."
    bash scripts/run_venv.sh
fi
echo

# ---- 4. COCO dataset -------------------------------------------------------
if [ "${SKIP_DATASET:-0}" = "1" ]; then
    echo "[3/4] SKIP_DATASET=1, skipping COCO download"
elif [ -d "datasets/coco/images/val2017" ] || [ -d "datasets/coco/val2017" ]; then
    echo "[3/4] datasets/coco/val2017 already present; skipping download"
else
    echo "[3/4] Fetching COCO 2017 (~25GB) via scripts/download_coco_dataset.sh ..."
    bash scripts/download_coco_dataset.sh
fi
echo

# ---- 5. Sanity check imports ----------------------------------------------
if [ "${SKIP_VERIFY:-0}" = "1" ]; then
    echo "[4/4] SKIP_VERIFY=1, skipping import check"
else
    echo "[4/4] Verifying the QAT/PTQ import chain ..."
    PY="${PY:-}"
    if [ -z "$PY" ] && [ -n "${QUANTIZATION_VENV:-}" ]; then
        PY="$QUANTIZATION_VENV/bin/python"
    fi
    if [ ! -x "$PY" ]; then
        echo "WARN: Python executable not found; set PY=<python> or QUANTIZATION_VENV=<venv-dir>. Skipping verify." >&2
    else
        "$PY" - <<'PY'
import sys
mods = [
    "torch", "numpy", "onnx", "ultralytics",
    "pulp", "huggingface_hub",
    "modelopt.torch.quantization", "modelopt.torch.export",
]
fail = []
for m in mods:
    try:
        __import__(m)
    except Exception as e:
        fail.append((m, repr(e)))
import torch
print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} "
      f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
if fail:
    for m, e in fail:
        print(f"  FAIL: import {m}: {e}")
    sys.exit(1)
print("import chain ok")
PY
    fi
fi

cat <<EOF

=== Bootstrap complete ===
Next:
  cd $(printf '%q' "$PROJECT_ROOT")
  source <venv-dir>/bin/activate

  # Resume the existing yolo26s baseline (if you copied yolo26s_ptq.pth):
  python yolo_quantization/qat/nvidia_modelopt_yolo_qat.py \\
    --models yolo26s \\
    --from-ptq runs/modelopt_qat/yolo26s/yolo26s_ptq.pth \\
    --qat-epochs 10 --qat-batches-per-epoch 200 \\
    --qat-log-every 20 --qat-eval-every 5 --seed 0 \\
    --batch 16 --val-batch 8 --skip-fp32-eval

  # Or run a fresh model (e.g. yolo26x on a 24GB+ GPU):
  python yolo_quantization/qat/nvidia_modelopt_yolo_qat.py \\
    --models yolo26x --qat-epochs 10 --qat-batches-per-epoch 200 \\
    --qat-log-every 20 --qat-eval-every 5 --seed 0 \\
    --batch 16 --val-batch 8 --device 0

  # Run helper tests (no GPU required):
  python -m pytest tests/ -q
EOF
