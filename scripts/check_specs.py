#!/usr/bin/env python3
"""Validate the specification constitution, feature packets, and local Markdown links."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from urllib.parse import unquote

CONSTITUTION_FILES = ("mission.md", "tech-stack.md", "roadmap.md")
PACKET_FILES = ("requirements.md", "plan.md", "validation.md")
PACKET_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}-[a-z0-9][a-z0-9-]*$")
REQUIREMENT_ID_RE = re.compile(r"\[(R-\d+)\]")
LINK_RE = re.compile(
    r"!?\[[^\]]*\]\(\s*(<[^>]*>|[^\s)]+)(?:\s+[\"'][^\"']*[\"'])?\s*\)"
)
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
SKIP_DIRS = {".git", ".ruff_cache", ".pytest_cache", "__pycache__", "node_modules"}
SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _strip_code(text: str) -> str:
    """Remove fenced blocks and inline code so examples are not checked as links."""
    lines: list[str] = []
    fence_char: str | None = None
    fence_len = 0
    for line in text.splitlines():
        match = FENCE_RE.match(line)
        if match:
            marker = match.group(1)
            if fence_char is None:
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                fence_char = None
                fence_len = 0
            continue
        if fence_char is None:
            lines.append(line)
    text = "\n".join(lines)
    return re.sub(r"`[^`\n]*`", "", text)


def _check_local_links(root: Path) -> list[str]:
    errors: list[str] = []
    for path in sorted(root.rglob("*.md")):
        rel_parts = path.relative_to(root).parts
        if any(part in SKIP_DIRS or part.startswith(".") for part in rel_parts[:-1]):
            continue
        rel_file = path.relative_to(root).as_posix()
        text = _strip_code(_read_text(path))
        for match in LINK_RE.finditer(text):
            raw_target = match.group(1).strip()
            if raw_target.startswith("<") and raw_target.endswith(">"):
                raw_target = raw_target[1:-1].strip()
            if not raw_target or raw_target.startswith("#") or SCHEME_RE.match(raw_target):
                continue
            target = unquote(raw_target.split("#", 1)[0].split("?", 1)[0])
            if not target:
                continue
            if target.startswith("/"):
                resolved = (root / target.lstrip("/")).resolve()
            else:
                resolved = (path.parent / target).resolve()
            if not resolved.is_relative_to(root.resolve()):
                errors.append(f"{rel_file}: link escapes repository: {raw_target}")
            elif not resolved.exists():
                errors.append(f"{rel_file}: broken link target does not exist: {raw_target}")
    return errors


def _check_packets(root: Path) -> list[str]:
    errors: list[str] = []
    specs = root / "specs"
    if not specs.is_dir():
        return ["specs/: directory does not exist"]
    for name in CONSTITUTION_FILES:
        path = specs / name
        if not path.is_file():
            errors.append(f"specs/{name}: missing")
        elif not _read_text(path).strip():
            errors.append(f"specs/{name}: file is empty")

    for child in sorted(specs.iterdir()):
        if not child.is_dir():
            continue
        rel = child.relative_to(root).as_posix()
        if not PACKET_DIR_RE.match(child.name):
            errors.append(f"{rel}: feature packet directory must be named YYYY-MM-DD-slug")
            continue
        for name in PACKET_FILES:
            path = child / name
            if not path.is_file():
                errors.append(f"{rel}: missing {name}")
            elif not _read_text(path).strip():
                errors.append(f"{rel}/{name}: file is empty")

        requirements = child / "requirements.md"
        validation = child / "validation.md"
        if not requirements.is_file() or not validation.is_file():
            continue
        requirement_ids = sorted(set(REQUIREMENT_ID_RE.findall(_read_text(requirements))))
        if not requirement_ids:
            errors.append(f"{rel}/requirements.md: no [R-n] requirement IDs found")
        validation_text = _read_text(validation)
        for requirement_id in requirement_ids:
            if not re.search(rf"\b{re.escape(requirement_id)}\b", validation_text):
                errors.append(
                    f"{rel}/validation.md: requirement {requirement_id} is not referenced"
                )
        if "evidence log" not in validation_text.lower():
            errors.append(f"{rel}/validation.md: missing Evidence Log section")
    return errors


def check_specs(root: Path) -> list[str]:
    """Return specification and local-link errors under *root*."""
    root = root.resolve()
    errors = _check_packets(root)
    errors.extend(_check_local_links(root))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    errors = check_specs(args.root)
    if errors:
        print("Spec check failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    print("Spec check passed: constitution, feature packets, traceability, and local links resolve.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
