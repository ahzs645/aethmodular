"""Relative links in the repository's Markdown must resolve.

A link may point at a generated output that is git-ignored (it exists once the
workflow that writes it has run), so those are allowed. Anything else that does
not exist is a broken link. ``deliverables/`` is excluded: each folder there is
a frozen copy of what was sent, and its links point into the tree as it was.
"""

from __future__ import annotations

import re
import subprocess
import urllib.parse
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_PREFIXES = ("deliverables/", "gallery/packages/")
LINK = re.compile(r"\[[^\]]*\]\(<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\)")
FENCE = re.compile(r"```.*?```", re.S)


def _git(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, input=stdin, capture_output=True, text=True
    )


def _markdown_files() -> list[str]:
    listed = _git("ls-files", "*.md")
    if listed.returncode != 0:
        pytest.skip("not a git checkout")
    return [f for f in listed.stdout.splitlines() if f and not f.startswith(EXCLUDED_PREFIXES)]


def _missing_links() -> list[tuple[str, str, str]]:
    missing = []
    for name in _markdown_files():
        path = REPO_ROOT / name
        text = FENCE.sub("", path.read_text(encoding="utf-8", errors="ignore"))
        for match in LINK.finditer(text):
            target = match.group(1)
            if re.match(r"^([a-zA-Z][a-zA-Z0-9+.-]*:|#)", target):
                continue
            target = urllib.parse.unquote(target.split("#", 1)[0])
            if not target or (path.parent / target).exists():
                continue
            resolved = (path.parent / target).resolve()
            try:
                relative = resolved.relative_to(REPO_ROOT).as_posix()
            except ValueError:
                relative = ""
            missing.append((name, target, relative))
    return missing


def test_relative_markdown_links_resolve_or_are_generated():
    missing = _missing_links()
    inside = [rel for _, _, rel in missing if rel]
    ignored = set(
        _git("check-ignore", "--no-index", "--stdin", stdin="\n".join(inside)).stdout.splitlines()
    )
    broken = [
        f"{name} -> {target}"
        for name, target, rel in missing
        if not rel or rel not in ignored
    ]
    assert not broken, "broken relative links:\n" + "\n".join(broken)
