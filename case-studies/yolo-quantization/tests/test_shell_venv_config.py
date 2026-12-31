from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _env_without_python_overrides() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("PY", None)
    env.pop("QUANTIZATION_VENV", None)
    env.pop("VIRTUAL_ENV", None)
    return env


def test_run_venv_requires_personal_venv_placeholder():
    result = subprocess.run(
        ["bash", "scripts/run_venv.sh"],
        cwd=REPO_ROOT,
        env=_env_without_python_overrides(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert result.returncode != 0
    assert "QUANTIZATION_VENV" in result.stderr
    assert "<venv-dir>" in result.stderr


def test_top_level_wrapper_requires_configured_python():
    result = subprocess.run(
        ["bash", "scripts/run_modelopt_yolo.sh", "--help"],
        cwd=REPO_ROOT,
        env=_env_without_python_overrides(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert result.returncode == 2
    assert "Set PY=<python> or" in result.stderr
    assert "QUANTIZATION_VENV=<venv-dir>" in result.stderr


def test_legacy_wrapper_requires_configured_python():
    result = subprocess.run(
        ["bash", "../../scripts/run_modelopt_yolo.sh", "--help"],
        cwd=REPO_ROOT,
        env=_env_without_python_overrides(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert result.returncode == 2
    assert "Set PY=<python> or" in result.stderr
    assert "QUANTIZATION_VENV=<venv-dir>" in result.stderr


def _write_fake_python(path: Path, capture_path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$@\" > '{capture_path}'\n"
    )
    path.chmod(0o755)


def test_case_and_root_wrappers_forward_modes_and_use_virtual_env(tmp_path):
    fake_python = tmp_path / "venv" / "bin" / "python"
    capture_path = tmp_path / "args.txt"
    _write_fake_python(fake_python, capture_path)
    env = _env_without_python_overrides()
    env["VIRTUAL_ENV"] = str(tmp_path / "venv")

    case_result = subprocess.run(
        [
            "bash",
            "scripts/run_modelopt_yolo.sh",
            "qat",
            "--models",
            "yolo26s",
            "--data",
            "configs/custom.yaml",
            "--qat-epochs",
            "3",
        ],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert case_result.returncode == 0, case_result.stderr
    case_args = capture_path.read_text().splitlines()
    assert case_args == [
        "yolo_quantization/qat/nvidia_modelopt_yolo_qat.py",
        "--models",
        "yolo26s",
        "--data",
        "configs/custom.yaml",
        "--qat-epochs",
        "3",
    ]

    root_result = subprocess.run(
        [
            "bash",
            "../../scripts/run_modelopt_yolo.sh",
            "ptq",
            "--models",
            "yolo11s",
            "--data=configs/custom.yaml",
            "--quant-modes",
            "int8",
        ],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert root_result.returncode == 0, root_result.stderr
    assert capture_path.read_text().splitlines() == [
        "yolo_quantization/ptq/nvidia_modelopt_yolo.py",
        "--models",
        "yolo11s",
        "--data=configs/custom.yaml",
        "--quant-modes",
        "int8",
    ]


def test_wrapper_help_does_not_trigger_coco_download(tmp_path):
    fake_python = tmp_path / "python"
    capture_path = tmp_path / "help-args.txt"
    _write_fake_python(fake_python, capture_path)
    env = _env_without_python_overrides()
    env["PY"] = str(fake_python)

    result = subprocess.run(
        ["bash", "../../scripts/run_modelopt_yolo.sh", "--help"],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert capture_path.read_text().splitlines() == [
        "yolo_quantization/qat/nvidia_modelopt_yolo_qat.py",
        "--help",
    ]


def test_local_cloud_bootstrap_skip_mode_uses_checkout_without_git_update(tmp_path):
    fake_python = tmp_path / "python3.12"
    fake_python.write_text("#!/bin/sh\nexit 0\n")
    fake_python.chmod(0o755)
    env = _env_without_python_overrides()
    env.update(
        {
            "PATH": f"{tmp_path}:/usr/bin:/bin",
            "SKIP_VENV": "1",
            "SKIP_DATASET": "1",
            "SKIP_VERIFY": "1",
        }
    )

    result = subprocess.run(
        ["bash", "scripts/cloud_bootstrap.sh"],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Using the current checkout without updating it." in result.stdout
    assert "pulling latest" not in result.stdout
    assert "SKIP_DATASET=1" in result.stdout
    assert f"cd {REPO_ROOT}" in result.stdout


def test_pipeline_project_root_follows_case_or_root_invocation_path():
    code = (
        "import importlib.util, sys; "
        "spec = importlib.util.spec_from_file_location('path_check', sys.argv[1]); "
        "module = importlib.util.module_from_spec(spec); "
        "sys.modules[spec.name] = module; "
        "spec.loader.exec_module(module); "
        "print(module.PROJECT_ROOT)"
    )
    cases = (
        (
            REPO_ROOT / "yolo_quantization/ptq/nvidia_modelopt_yolo.py",
            REPO_ROOT,
        ),
        (
            REPO_ROOT / "../../yolo_quantization/qat/nvidia_modelopt_yolo_qat.py",
            REPO_ROOT.parent.parent,
        ),
    )

    for script_path, expected_root in cases:
        result = subprocess.run(
            [sys.executable, "-c", code, str(script_path)],
            cwd=REPO_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert Path(result.stdout.strip()) == expected_root


def test_ao_cli_sibling_import_preserves_case_and_root_invocation_paths():
    root = REPO_ROOT.parent.parent
    script = "yolo_quantization/qat/pytorch_ao_yolo_qat.py"
    code = "print('AO_PROJECT_ROOT', PROJECT_ROOT); print('AO_OUT_ROOT', OUT_ROOT)\n"

    for cwd, expected_root in ((REPO_ROOT, REPO_ROOT), (root, root)):
        result = subprocess.run(
            [sys.executable, "-i", script, "--help"],
            cwd=cwd,
            input=code,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert f"AO_PROJECT_ROOT {expected_root}" in result.stdout
        assert f"AO_OUT_ROOT {expected_root / 'runs/pytorch_ao_qat'}" in result.stdout
