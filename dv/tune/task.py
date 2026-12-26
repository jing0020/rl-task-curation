"""Harbor task folders: copying versions, listing what an edit changed, basic shape checks."""
from __future__ import annotations

import difflib
import json
import shutil
from pathlib import Path

from ..harbor_tasks import test_names

REQUIRED = ("instruction.md", "task.toml", "solution/solve.sh", "tests/test.sh")


def files(task: Path) -> dict[str, bytes]:
    return {str(f.relative_to(task)): f.read_bytes() for f in sorted(task.rglob("*"))
            if f.is_file() and "__pycache__" not in f.parts}


def copy(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))


def missing(task: Path) -> list[str]:
    return [r for r in REQUIRED if not (task / r).is_file()]


def changed(old: Path, new: Path) -> list[str]:
    a, b = files(old), files(new)
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))


def diff(old: Path, new: Path) -> str:
    a, b = files(old), files(new)
    out = []
    for k in changed(old, new):
        x, y = (s.get(k, b"").decode(errors="replace").splitlines() for s in (a, b))
        out += difflib.unified_diff(x, y, f"before/{k}", f"after/{k}", lineterm="", n=2)
    return "\n".join(out)


def only_grading_changed(old: Path, new: Path) -> bool:
    """True if the solver sees exactly the same task, so its old answers can be graded again."""
    return all(k.startswith(("tests/", "solution/")) for k in changed(old, new))


def sync_expected_tests(task: Path) -> None:
    """Converted tasks list the tests that must pass. Rewrite the list after an edit to the tests."""
    names, tests = task / "tests/expected_tests.json", task / "tests/test_solution.py"
    if names.exists() and tests.exists():
        names.write_text(json.dumps(test_names(tests.read_text()), indent=1) + "\n")
