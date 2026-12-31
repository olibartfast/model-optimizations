from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_specs.py"
SPEC = importlib.util.spec_from_file_location("check_specs", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
CHECKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKER)


class SpecsCheckerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.specs = self.root / "specs"
        self.specs.mkdir()
        for name in CHECKER.CONSTITUTION_FILES:
            (self.specs / name).write_text(f"# {name}\n\nContent.\n", encoding="utf-8")
        self.packet = self.specs / "2026-12-31-demo"
        self.packet.mkdir()
        (self.packet / "requirements.md").write_text(
            "# Requirements\n\n- [R-1] Demo behavior.\n- [R-2] Another behavior.\n",
            encoding="utf-8",
        )
        (self.packet / "plan.md").write_text("# Plan\n\n- Implement the demo.\n", encoding="utf-8")
        (self.packet / "validation.md").write_text(
            "# Validation\n\n## Evidence Log\n\n| ID | Check | Result |\n"
            "| --- | --- | --- |\n| V-1 | R-1 and R-2 | pass |\n",
            encoding="utf-8",
        )
        (self.root / "README.md").write_text("[Specs](specs/mission.md)\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_valid_specs_and_links_pass(self) -> None:
        self.assertEqual(CHECKER.check_specs(self.root), [])

    def test_missing_constitution_file_is_reported(self) -> None:
        (self.specs / "roadmap.md").unlink()
        errors = CHECKER.check_specs(self.root)
        self.assertTrue(any("specs/roadmap.md: missing" in error for error in errors), errors)

    def test_empty_constitution_file_is_reported(self) -> None:
        (self.specs / "mission.md").write_text("  \n", encoding="utf-8")
        errors = CHECKER.check_specs(self.root)
        self.assertTrue(any("specs/mission.md: file is empty" in error for error in errors), errors)

    def test_missing_packet_file_is_reported(self) -> None:
        (self.packet / "plan.md").unlink()
        errors = CHECKER.check_specs(self.root)
        self.assertTrue(any("missing plan.md" in error for error in errors), errors)

    def test_malformed_packet_directory_is_reported(self) -> None:
        (self.specs / "not-a-dated-packet").mkdir()
        errors = CHECKER.check_specs(self.root)
        self.assertTrue(any("YYYY-MM-DD-slug" in error for error in errors), errors)

    def test_requirement_missing_from_validation_is_reported(self) -> None:
        (self.packet / "validation.md").write_text(
            "# Validation\n\n## Evidence Log\n\n| ID | Check | Result |\n"
            "| --- | --- | --- |\n| V-1 | R-1 | pass |\n",
            encoding="utf-8",
        )
        errors = CHECKER.check_specs(self.root)
        self.assertTrue(any("R-2" in error and "validation.md" in error for error in errors), errors)

    def test_missing_evidence_log_is_reported(self) -> None:
        (self.packet / "validation.md").write_text(
            "# Validation\n\nR-1 and R-2 are mentioned.\n", encoding="utf-8"
        )
        errors = CHECKER.check_specs(self.root)
        self.assertTrue(any("Evidence Log" in error for error in errors), errors)

    def test_broken_local_link_is_reported(self) -> None:
        (self.root / "README.md").write_text(
            "[Missing](docs/missing.md)\n", encoding="utf-8"
        )
        errors = CHECKER.check_specs(self.root)
        self.assertTrue(any("broken link" in error for error in errors), errors)

    def test_external_anchor_and_code_links_are_ignored(self) -> None:
        (self.root / "README.md").write_text(
            "[Web](https://example.com/x) [Anchor](#section) [Mail](mailto:a@b.c)\n\n"
            "```markdown\n[Broken](missing.md)\n```\n\n"
            "Inline `[Broken](missing-too.md)` is ignored.\n",
            encoding="utf-8",
        )
        self.assertEqual(CHECKER.check_specs(self.root), [])

    def test_link_escaping_repository_is_reported(self) -> None:
        (self.root / "README.md").write_text(
            "[Escape](../outside.md)\n", encoding="utf-8"
        )
        errors = CHECKER.check_specs(self.root)
        self.assertTrue(any("escapes repository" in error for error in errors), errors)


if __name__ == "__main__":
    unittest.main()
