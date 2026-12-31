from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_registry.py"
SPEC = importlib.util.spec_from_file_location("check_registry", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
CHECKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKER)


class RegistryCheckerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.case = self.root / "case-studies" / "demo"
        self.case.mkdir(parents=True)
        (self.case / "README.md").write_text("Demo case\n", encoding="utf-8")
        (self.case / "AGENTS.md").write_text("Demo guidance\n", encoding="utf-8")
        (self.root / "README.md").write_text("[Demo](case-studies/demo/)\n", encoding="utf-8")
        (self.case / "evidence.md").write_text("Recorded result\n", encoding="utf-8")
        self.entry = {
            "id": "demo",
            "path": "case-studies/demo",
            "task": "Example task",
            **{
                category: {"status": "recorded", "evidence": ["case-studies/demo/evidence.md"]}
                for category in CHECKER.CATEGORIES
            },
        }

    def tearDown(self) -> None:
        self.temp.cleanup()

    def check(self, *entries: dict[str, object]) -> list[str]:
        return CHECKER.check_data(self.root, {"version": 1, "models": list(entries)})

    def test_valid_catalog_passes(self) -> None:
        self.assertEqual(self.check(self.entry), [])

    def test_duplicate_ids_are_rejected(self) -> None:
        duplicate = dict(self.entry)
        duplicate["path"] = "case-studies/second"
        (self.root / "case-studies" / "second").mkdir()
        errors = self.check(self.entry, duplicate)
        self.assertTrue(any("duplicate id" in error for error in errors))

    def test_path_traversal_is_rejected(self) -> None:
        unsafe = dict(self.entry, path="case-studies/../outside")
        errors = self.check(unsafe)
        self.assertTrue(any("direct child" in error for error in errors))

    def test_case_symlink_must_resolve_to_direct_child(self) -> None:
        nested = self.case / "nested"
        nested.mkdir()
        (nested / "README.md").write_text("Nested\n", encoding="utf-8")
        (nested / "AGENTS.md").write_text("Nested guidance\n", encoding="utf-8")
        (self.root / "case-studies" / "alias").symlink_to(nested, target_is_directory=True)
        unsafe = dict(self.entry, path="case-studies/alias")
        errors = self.check(unsafe)
        self.assertTrue(any("resolve to a direct child" in error for error in errors))

    def test_evidence_escape_and_missing_file_are_rejected(self) -> None:
        unsafe = dict(self.entry)
        unsafe["correctness"] = {"status": "recorded", "evidence": ["../outside.md"]}
        errors = self.check(unsafe)
        self.assertTrue(any("escapes repository" in error for error in errors))
        unsafe["correctness"] = {"status": "recorded", "evidence": ["case-studies/demo/missing.md"]}
        errors = self.check(unsafe)
        self.assertTrue(any("evidence file does not exist" in error for error in errors))

    def test_unregistered_case_is_rejected(self) -> None:
        (self.root / "case-studies" / "extra").mkdir()
        errors = self.check(self.entry)
        self.assertTrue(any("unregistered case-study directory" in error for error in errors))

    def test_duplicate_case_paths_are_rejected(self) -> None:
        duplicate = dict(self.entry, id="second")
        errors = self.check(self.entry, duplicate)
        self.assertTrue(any("duplicate case path" in error for error in errors))

    def test_malformed_status_is_reported_without_crashing(self) -> None:
        malformed = dict(self.entry)
        malformed["performance"] = {"status": ["recorded"], "evidence": []}
        errors = self.check(malformed)
        self.assertTrue(any("performance.status" in error for error in errors))

    def test_recorded_status_requires_evidence(self) -> None:
        incomplete = dict(self.entry)
        incomplete["performance"] = {"status": "recorded", "evidence": []}
        errors = self.check(incomplete)
        self.assertTrue(any("needs evidence" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
