"""Repository hygiene tests: forbidden IDE paths and strict ASCII enforcement."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_IDE_PATHS = frozenset(
    {
        ".agents",
        ".claude",
        ".grok",
        ".opencode",
        ".pi",
        "AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        "GROK.md",
    }
)

IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "target",
        "dist",
        "build",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
    }
)

TEXT_SUFFIXES = frozenset({".rs", ".py", ".toml", ".yml", ".yaml", ".md", ".ipynb", ".rb", ".html"})
TEXT_NAMES = frozenset({"LICENSE", ".gitignore"})


def test_zero_forbidden_ide_paths() -> None:
    hits: list[str] = []
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in IGNORED_DIRS]
        for d in list(dirs):
            if d in FORBIDDEN_IDE_PATHS:
                hits.append(str(Path(root) / d))
        for f in files:
            if f in FORBIDDEN_IDE_PATHS:
                hits.append(str(Path(root) / f))
    assert not hits, f"Forbidden IDE paths found: {hits}"


def test_all_source_files_are_strictly_ascii() -> None:
    non_ascii: list[str] = []
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in IGNORED_DIRS]
        for f in files:
            p = Path(root) / f
            if p.suffix in TEXT_SUFFIXES or p.name in TEXT_NAMES:
                text = p.read_text(encoding="utf-8")
                if not text.isascii():
                    non_ascii.append(str(p.relative_to(REPO_ROOT)))
    assert not non_ascii, f"Non-ASCII files found: {non_ascii}"
