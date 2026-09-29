"""Regression checks for failures that must prevent a patched image from shipping."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("patch_runner", Path(__file__).parents[1] / "apply.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def test_wheel_version_literal_without_import(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {}, clear=True):
            root = Path(temp)
            (root / "vllm").mkdir()
            (root / "vllm/_version.py").write_text("__version__ = version = '0.30.0'\n")
            self.assertEqual(runner.detect_version(root), "0.30.0")

    def evaluate_fixture(self, apply_result=None):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            patch_dir = root / "patches"
            patch_dir.mkdir()
            (root / "target.py").write_text("value = 1\n")
            (patch_dir / "syntax.patch").write_text(
                "# severity: required\n# target: target.py\n"
                "--- a/target.py\n+++ b/target.py\n@@ -1 +1 @@\n-value = 1\n+value = (\n"
            )
            with patch.object(runner, "PATCH_DIR", patch_dir), patch.dict(
                os.environ, {"PATCH_VLLM_VERSION": "0.30.0"}
            ):
                if apply_result is not None:
                    with patch.object(runner, "apply", return_value=apply_result):
                        return runner.evaluate(root, dry_run_only=False)
                return runner.evaluate(root, dry_run_only=False)

    def test_compile_failure_fails_required_patch(self):
        result = self.evaluate_fixture()
        self.assertFalse(result["ok"])
        self.assertEqual(result["patches"][0]["status"], "failed")
        self.assertIn("py_compile", result["patches"][0]["error"])

    def test_apply_failure_is_reported(self):
        result = self.evaluate_fixture((False, "application failed"))
        self.assertFalse(result["ok"])
        self.assertEqual(result["patches"][0]["error"], "application failed")


if __name__ == "__main__":
    unittest.main()
