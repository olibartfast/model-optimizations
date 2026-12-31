#!/usr/bin/env python3
"""Validate the case-study catalog and repository-local evidence links."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

CATEGORIES = ("contract", "correctness", "export", "performance", "integration")
EMPTY_EVIDENCE_STATUSES = {"not-assessed", "not-recorded", "pending"}


def check_data(root: Path, data: Any) -> list[str]:
    """Return catalog errors for parsed registry data under *root*."""
    root = root.resolve()
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["registry.yaml: top-level value must be an object"]
    if data.get("version") != 1:
        errors.append("registry.yaml: version must be 1")

    cases = data.get("models")
    if not isinstance(cases, list) or not cases:
        return errors + ["registry.yaml: models must be a non-empty list"]

    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    registered_paths: set[str] = set()
    for index, case in enumerate(cases):
        label = f"models[{index}]"
        if not isinstance(case, dict):
            errors.append(f"{label}: expected an object")
            continue

        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            errors.append(f"{label}: id must be a non-empty string")
            case_id = label
        if case_id in seen_ids:
            errors.append(f"{label}: duplicate id {case_id!r}")
        seen_ids.add(case_id)

        rel_path = case.get("path")
        if not isinstance(rel_path, str) or not rel_path:
            errors.append(f"{case_id}: path must be a non-empty relative path")
            continue
        path = Path(rel_path)
        if path.is_absolute() or len(path.parts) != 2 or path.parts[0] != "case-studies":
            errors.append(f"{case_id}: path must be a direct child of case-studies/: {rel_path}")
            continue
        if rel_path in seen_paths:
            errors.append(f"{case_id}: duplicate case path {rel_path!r}")
        seen_paths.add(rel_path)
        registered_paths.add(rel_path)

        case_dir = root / path
        resolved_case_dir = case_dir.resolve()
        if not resolved_case_dir.is_relative_to(root):
            errors.append(f"{case_id}: case path escapes repository: {rel_path}")
        elif resolved_case_dir.parent != (root / "case-studies").resolve():
            errors.append(f"{case_id}: case path must resolve to a direct child of case-studies/: {rel_path}")
        elif not resolved_case_dir.is_dir():
            errors.append(f"{case_id}: case directory does not exist: {rel_path}")
        else:
            for required_file in ("README.md", "AGENTS.md"):
                if not (resolved_case_dir / required_file).is_file():
                    errors.append(f"{case_id}: missing {required_file}: {rel_path}/{required_file}")

        task = case.get("task")
        if not isinstance(task, str) or not task.strip():
            errors.append(f"{case_id}: task must be a non-empty string")

        for category in CATEGORIES:
            entry = case.get(category)
            if not isinstance(entry, dict):
                errors.append(f"{case_id}: {category} must have status and evidence")
                continue
            status = entry.get("status")
            if not isinstance(status, str) or not status.strip():
                errors.append(f"{case_id}: {category}.status must be a non-empty string")
            evidence = entry.get("evidence")
            if not isinstance(evidence, list) or any(not isinstance(item, str) for item in evidence):
                errors.append(f"{case_id}: {category}.evidence must be a list of paths")
                continue
            if not evidence and isinstance(status, str) and status not in EMPTY_EVIDENCE_STATUSES:
                errors.append(f"{case_id}: {category} needs evidence for status {status!r}")
            for item in evidence:
                evidence_path = Path(item)
                resolved = (root / evidence_path).resolve()
                if evidence_path.is_absolute() or not resolved.is_relative_to(root):
                    errors.append(f"{case_id}: evidence path escapes repository: {item}")
                elif not resolved.is_file():
                    errors.append(f"{case_id}: evidence file does not exist: {item}")

    case_root = root / "case-studies"
    if not case_root.is_dir():
        errors.append("case-studies/: directory does not exist")
    else:
        for child in case_root.iterdir():
            if child.is_dir() and child.relative_to(root).as_posix() not in registered_paths:
                errors.append(f"unregistered case-study directory: {child.relative_to(root).as_posix()}")

    readme = root / "README.md"
    if not readme.is_file():
        errors.append("README.md: root catalog does not exist")
    else:
        content = readme.read_text(encoding="utf-8")
        for rel_path in registered_paths:
            if f"{rel_path}/" not in content:
                errors.append(f"README.md: catalog does not link to {rel_path}/")
    return errors


def check_registry(root: Path) -> list[str]:
    """Load registry.yaml as JSON-compatible YAML and validate its contents."""
    registry_path = root / "registry.yaml"
    try:
        data = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"registry.yaml: cannot parse JSON-compatible YAML: {exc}"]
    return check_data(root, data)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    errors = check_registry(args.root)
    if errors:
        print("Registry check failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    print("Registry check passed: all case paths and evidence links resolve.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
