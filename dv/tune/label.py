"""Ask the author why attempts failed, and check the answer against the evidence."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from . import task as T
from .author import BadAnswer

LABELS = {
    "unclear_task": "The instruction is ambiguous, incomplete or misleading. The attempt is a reasonable reading "
                    "of it, and the tests reject it.",
    "faulty_tests": "The tests (or the reference solution) are wrong: they contradict the instruction, or demand "
                    "something it never mentions and a careful engineer could not infer.",
    "overlooked": "The instruction plainly states a rule, and the attempt shows no sign of trying to follow it. The solver "
                  "did not notice it or ignored it, so the failure does not show that the problem is hard.",
    "real_difficulty": "The instruction and tests are fair, and the attempt tries to do what is asked and gets it wrong.",
    "broken_file": "The solution file does not load, for a reason that has nothing to do with the problem asked: its own "
                   "example checks fail, an import is missing, or it holds tests instead of the function.",
    "harness": "The attempt was lost to something outside the task, such as a cut-off answer, a missing file or a "
               "wrong output format.",
}
DEFECTS = ("unclear_task", "faulty_tests")
NOT_THE_TASK = ("broken_file", "harness")        # these say nothing about the task

REQUEST = """# Label why these attempts failed

An RL coding task was attempted {n} times by the model `{solver}`; {k} attempts passed. Decide why each
failed attempt below failed.

- `task/` is the whole task: instruction, tests and reference solution. The model saw only `instruction.md`.
- `evidence/summary.md` counts failures per test.
- `evidence/<attempt>.md` holds one attempt: its trajectory and the failing tests' output.

Labels:
{labels}

How to decide:
1. Work out from `instruction.md` alone what a correct answer is. Then compare that with the tests.
2. If a failing assertion follows from the instruction, the label is `real_difficulty` or `overlooked`, even when
   every attempt fails it. It is `overlooked` only if nothing in the answer deals with the rule that the assertion checks.
   Following a rule but missing a consequence of it is `real_difficulty`. So is code with a syntax error, unless its logic is right.
3. A test that every attempt fails in the same way is a reason to look for a defect. It is not proof of one.
4. An attempt that fails several tests gets the label of the failure that would remain if the others were fixed;
   use `real_difficulty` or `overlooked` if any fair test fails. If the file did not load, no test ran: judge the code in it.

Write `answer.json`:

```json
{{"labels": {{"<attempt>": {{"label": "<one label>", "quote": "<text copied exactly from task/ or evidence/ that shows it>",
                         "why": "<one sentence>"}}}},
 "defect": "<what is wrong with the instruction or tests, or which stated rule was overlooked, or an empty string>"}}
```

Label every one of: {attempts}
Do not change any other file.
"""


def render(a: dict, limit: int = 6000) -> str:
    """One attempt as text. Long trajectories keep their start and, mostly, their end."""
    out = []
    for s in a["steps"]:
        if s.get("source") == "system":
            continue
        out.append(f"### {s.get('source')}\n{_text(s.get('message'))}")
        for c in s.get("tool_calls") or []:
            out.append(f"[tool call] {c.get('function_name')} {json.dumps(c.get('arguments'), ensure_ascii=False)}")
        for r in (s.get("observation") or {}).get("results") or []:
            out.append(f"[tool result] {_text(r.get('content'))}")
        if (s.get("extra") or {}).get("finish_reason") == "length":
            out.append("[the answer was cut off at the token limit]")
    body = "\n\n".join(out) or "(no trajectory was recorded)"
    if len(body) > limit:
        body = body[:limit // 4] + "\n\n[... cut ...]\n\n" + body[-3 * limit // 4:]
    failed = [f"### {t}\n{a['test_messages'].get(t, '').strip()}" for t, o in a["tests"].items() if o != "passed"]
    failed += [f"### before the tests\n{m}" for t, m in a["test_messages"].items() if t not in a["tests"]]
    return f"# {a['trial']}\n\n## Trajectory\n\n{body}\n\n## Failing tests\n\n" + (
        "\n\n".join(failed) or "(no per-test report)") + "\n"


def _text(m) -> str:
    return m if isinstance(m, str) else "\n".join(p.get("text") or f"[{p.get('type')}]" for p in m or [])


def write_evidence(folder: Path, attempts: list[dict], shown: list[dict], passed: int = 0) -> None:
    ev = folder / "evidence"
    ev.mkdir(parents=True, exist_ok=True)
    valid = [a for a in attempts if a["passed"] is not None]
    fails = Counter(t for a in valid for t, o in a["tests"].items() if o != "passed")
    rows = "\n".join(f"| {t} | {c} |" for t, c in fails.most_common()) or "| (none) | 0 |"
    (ev / "summary.md").write_text(f"{sum(a['passed'] for a in valid)} of {len(valid)} attempts passed.\n\n"
                                   f"| Test | Attempts failing it |\n|---|---|\n{rows}\n")
    for a in shown:
        (ev / f"{a['trial']}.md").write_text(render(a))
    for a in [a for a in valid if a["passed"]][:passed]:
        (ev / f"passed-{a['trial']}.md").write_text(render(a))


def near(attempts: list[dict]) -> float:
    """Average share of tests that the failed attempts passed; 0.5 if there is nothing to go on."""
    shares = [sum(o == "passed" for o in a["tests"].values()) / len(a["tests"])
              for a in attempts if a["passed"] is False and a["tests"]]
    return sum(shares) / len(shares) if shares else 0.5


def pick_failures(attempts: list[dict], limit: int) -> list[dict]:
    """Up to `limit` failures, taking one from each distinct set of failing tests before repeating any."""
    groups: dict = {}
    for a in attempts:
        if a["passed"] is False:
            groups.setdefault(tuple(sorted(t for t, o in a["tests"].items() if o != "passed")), []).append(a)
    order, queues = [], sorted(groups.values(), key=len, reverse=True)
    while any(queues) and len(order) < limit:
        for q in queues:
            if q and len(order) < limit:
                order.append(q.pop(0))
    return order


def request(folder: Path, task: Path, solver: str, attempts: list[dict], limit: int) -> list[str]:
    valid, shown = [a for a in attempts if a["passed"] is not None], pick_failures(attempts, limit)
    if not folder.exists():
        write_evidence(folder, attempts, shown)
        T.copy(task, folder / "task")
        names = [a["trial"] for a in shown]
        (folder / "REQUEST.md").write_text(REQUEST.format(
            n=len(valid), k=sum(a["passed"] for a in valid), solver=solver, attempts=", ".join(names),
            labels="\n".join(f"- `{k}`: {v}" for k, v in LABELS.items())))
    return [a["trial"] for a in shown]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def check(answer: dict, folder: Path, names: list[str]) -> None:
    """Refuse missing or unknown labels, and quotes that appear nowhere in the evidence."""
    labels = answer.get("labels")
    if not isinstance(labels, dict):
        raise BadAnswer("answer.json has no `labels` object")
    if set(labels) != set(names):
        raise BadAnswer(f"label exactly these attempts: {', '.join(names)}")
    shared = _norm("\n".join(f.read_text(errors="replace") for f in sorted((folder / "task").rglob("*")) if f.is_file()))
    for n, x in labels.items():
        if not isinstance(x, dict) or x.get("label") not in LABELS:
            raise BadAnswer(f"{n}: the label must be one of {', '.join(LABELS)}")
        q = _norm(str(x.get("quote", "")))
        if len(q) < 8 or q not in shared + " " + _norm((folder / "evidence" / f"{n}.md").read_text()):
            raise BadAnswer(f"{n}: the quote must be copied exactly from task/ or from this attempt's evidence")
