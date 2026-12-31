from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys
import unittest


CASE_ROOT = Path(__file__).resolve().parents[1]
CLI_SCRIPTS = (
    "nvidia_modelopt_rfdetr_qat.py",
    "pytorch_ao_rfdetr_qat.py",
    "rfdetr_batch_sweep.py",
    "rfdetr_trt.py",
)


class RFDETRCliHelpTests(unittest.TestCase):
    def test_imported_project_paths_are_case_local(self) -> None:
        code = (
            "import json; "
            "from rfdetr_quantization import nvidia_modelopt_rfdetr_qat as modelopt; "
            "from rfdetr_quantization import pytorch_ao_rfdetr_qat as ao; "
            "print(json.dumps({'project': str(modelopt.PROJECT_ROOT), "
            "'val': str(modelopt.VAL_DIR), 'train': str(modelopt.TRAIN_DIR), "
            "'ann': str(modelopt.ANN_FILE), 'modelopt_out': str(modelopt.OUT_ROOT), "
            "'ao_out': str(ao.OUT_ROOT)}))"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=CASE_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        paths = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual(Path(paths["project"]), CASE_ROOT)
        self.assertEqual(Path(paths["val"]), CASE_ROOT / "datasets/coco/images/val2017")
        self.assertEqual(Path(paths["train"]), CASE_ROOT / "datasets/coco/images/train2017")
        self.assertEqual(Path(paths["ann"]), CASE_ROOT / "datasets/coco/annotations/instances_val2017.json")
        self.assertEqual(Path(paths["modelopt_out"]), CASE_ROOT / "runs/modelopt_qat")
        self.assertEqual(Path(paths["ao_out"]), CASE_ROOT / "runs/pytorch_ao_qat")

    def test_all_cli_help_commands_exit_without_loading_models(self) -> None:
        for name in CLI_SCRIPTS:
            script = CASE_ROOT / "rfdetr_quantization" / name
            with self.subTest(script=name):
                result = subprocess.run(
                    [sys.executable, str(script), "--help"],
                    cwd=CASE_ROOT,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout.lower())


if __name__ == "__main__":
    unittest.main()
