"""Harbor task folders: copying versions, listing what an edit changed, basic shape checks."""
from __future__ import annotations

import ast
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


def _cores(src: str) -> list[str]:
    """Each function's body without docstring and leading checks (an `if` that only raises or returns at once)."""
    out = []
    for f in ast.parse(src).body:
        if isinstance(f, ast.FunctionDef):
            body = f.body[1:] if ast.get_docstring(f) is not None else list(f.body)
            while body and isinstance(body[0], ast.If) and not body[0].orelse and len(body[0].body) == 1 \
                    and isinstance(body[0].body[0], (ast.Raise, ast.Return)):
                body.pop(0)
            out.append("".join(ast.dump(x) for x in body))
    return out


def only_checks_added(old: Path, new: Path) -> bool:
    """True if the new reference solution is the old one behind input checks or special cases."""
    a, b = (x / "solution/solution.py" for x in (old, new))
    if not a.exists() or not b.exists():
        return False
    a, b = _cores(a.read_text()), _cores(b.read_text())
    return bool(a) and a == b


def add_reminder(task: Path, text: str) -> None:
    """Put `text` in bold at the end of the question (converted tasks end with a note on where to write the answer)."""
    f = task / "instruction.md"
    question, sep, tail = f.read_text().rpartition("\n\n---\n\n")
    f.write_text(f"{question or tail}\n\n**{text}**\n" + (sep.lstrip("\n") and "\n" + sep.lstrip("\n") + tail if sep else ""))


def alias_renamed(old: Path, new: Path) -> None:
    """If `new` renames the one function of `old`, make `old` answer to the new name too. Otherwise the old solution
    would fail the new tests only because of its name."""
    if old.exists() and new.exists():
        a, b = ([f.name for f in ast.parse(x.read_text()).body if isinstance(f, ast.FunctionDef)] for x in (old, new))
        gone, added = [x for x in a if x not in b], [x for x in b if x not in a]
        if len(gone) == len(added) == 1:
            old.write_text(old.read_text().rstrip() + f"\n\n{added[0]} = {gone[0]}\n")
