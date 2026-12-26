"""Convert KodCode tasks into Harbor task folders.

    python -m dv.harbor_tasks --out runs/tasks  # the 20 tasks of tasksets/kodcode20.json
    harbor run -p runs/tasks -o runs/jobs -a oracle  # every reference solution should score 1

Layout of one task (Harbor schema 1.4, checked against Harbor 0.31.0):

    task.toml                 limits, separate verifier, and where the task came from
    instruction.md            the KodCode question, asking for /app/solution.py
    environment/Dockerfile    what the agent sees: Python 3.12, no tests, no solution
    solution/solve.sh         copies the KodCode reference solution into place (oracle agent only)
    tests/Dockerfile          the verifier's own container; only /app/solution.py is carried over
    tests/test.sh             runs pytest, then grade.py
    tests/grade.py            writes reward.txt (1 or 0) and tests.json (one status per test)
    tests/expected_tests.json the tests that must pass

Choices that are guesses, to revisit once real agents have run, are marked GUESS.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import shutil
import sys

from dv.kodcode import DATASET, load_tasks, passes_many

IMAGE = "python:3.12-slim-bookworm"
PIP = "pytest==8.4.1 pytest-timeout==2.4.0"
AGENT_TIMEOUT = 900        # GUESS: Harbor's template default; these are single-function tasks
TEST_TIMEOUT = 10          # seconds per test. GUESS: generous for these functions
SUITE_TIMEOUT = 300        # stops a hang that pytest-timeout cannot, below the verifier's own limit
MEMORY_MB = 2048           # GUESS: room for the agent's own tools
# Bands of a student's pass rate over 8 samples, drawn from equally, so the set covers easy to unsolved.
BANDS = [("zero", 0.0, 0.0), ("low", 0.125, 0.25), ("middle", 0.375, 0.625), ("high", 0.75, 0.875),
         ("one", 1.0, 1.0)]

DOCKERFILE_AGENT = f"FROM {IMAGE}\n\nWORKDIR /app\n"

DOCKERFILE_TESTS = f"""FROM {IMAGE}

RUN pip install --no-cache-dir {PIP}

WORKDIR /app

COPY . /tests/
"""

TEST_SH = f"""#!/bin/bash
# Tests run in an empty directory, with /app on the import path for `solution`.
cd "$(mktemp -d)"
export PYTHONPATH=/app PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
timeout -k 5 {SUITE_TIMEOUT} pytest /tests/test_solution.py -rA -p no:cacheprovider \\
  --timeout={TEST_TIMEOUT} --junitxml=/logs/verifier/junit.xml
cd / && python -I /tests/grade.py
"""

# The reward comes from the report rather than pytest's exit code: a solution that calls
# os._exit(0) on import would otherwise pass without a single test having run.
GRADE = r'''"""Turn pytest's JUnit report into tests.json and reward.txt. A test that never ran has failed."""
import json
import os
import xml.etree.ElementTree as ET

LOGS = "/logs/verifier"
expected = json.load(open("/tests/expected_tests.json"))
tests, messages = {}, {}
try:
    cases = list(ET.parse(os.path.join(LOGS, "junit.xml")).iter("testcase"))
except (OSError, ET.ParseError):
    cases = []
for case in cases:
    name = case.get("name", "")
    bad = [x for x in case if x.tag in ("failure", "error", "skipped")]
    if name.split("[")[0] in expected:
        if tests.get(name) != "failed":            # a teardown error is a second entry for the test
            tests[name] = "failed" if bad else "passed"
    if bad and name.split("[")[0] in expected:
        messages[name] = (bad[0].get("message") or bad[0].text or "")[:500]
    elif bad:                                      # the test file failed to import: keep the exception
        messages["import"] = ((bad[0].text or "").strip().splitlines() or ["unknown"])[-1][:500]
ran = {name.split("[")[0] for name in tests}
for name in expected:
    if name not in ran:
        tests[name] = "failed"
        messages.setdefault(name, "did not run (import error, crash or timeout)")
reward = int(bool(tests) and all(s == "passed" for s in tests.values()))
json.dump({"tests": tests, "messages": messages}, open(os.path.join(LOGS, "tests.json"), "w"), indent=1)
with open(os.path.join(LOGS, "reward.txt"), "w") as f:
    f.write(f"{reward}\n")
'''

SOLVE_SH = """#!/bin/bash
set -e
cp /solution/solution.py /app/solution.py
"""


def slug(task_id: str) -> str:
    return "kodcode-" + re.sub(r"[^a-z0-9]+", "-", task_id.lower()).strip("-")


def test_names(tests: str) -> list[str]:
    """Top-level test functions, in order. KodCode has no test classes."""
    names = [n.name for n in ast.parse(tests).body
             if isinstance(n, ast.FunctionDef) and n.name.startswith("test")]
    return list(dict.fromkeys(names))


def imported_modules(src: str) -> set[str]:
    mods = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            mods.add(n.module.split(".")[0])
    return mods


def test_file(tests: str) -> str:
    """About 12% of KodCode test files use the solution's functions without importing them."""
    return tests if "solution" in imported_modules(tests) else "from solution import *\n\n" + tests


def convertible(task) -> bool:
    """Only the standard library (plus pytest in the tests), so one small image fits every task."""
    try:
        mods = imported_modules(task["solution"]) | (imported_modules(task["tests"]) - {"pytest", "solution"})
        return bool(test_names(task["tests"])) and mods <= sys.stdlib_module_names
    except SyntaxError:
        return False


def instruction(task) -> str:
    sig = ", ".join(f"`{s.rstrip(':')}`" for s in task["signatures"])
    need = f"The file must define {sig}. " if sig else ""
    return (f"{task['question'].strip()}\n\n---\n\n"
            f"Write the complete Python solution to `/app/solution.py`. {need}"
            "It is checked by unit tests that import it as the module `solution`, on Python 3.12 with "
            "only the standard library installed.\n")


def task_toml(task, metadata: dict) -> str:
    meta = {"source": DATASET, "source_license": "CC-BY-NC-4.0", "kodcode_id": task["id"],
            "kodcode_subset": task["subset"], "kodcode_difficulty": task["difficulty"],
            "n_tests": len(test_names(task["tests"])), **metadata}
    lines = "\n".join(f"{k} = {json.dumps(v)}" for k, v in meta.items())   # JSON scalars are valid TOML
    return f"""schema_version = "1.4"
artifacts = ["/app/solution.py"]

[task]
name = "kodcode/{slug(task['id'])}"
description = "KodCode single-file Python task, graded by unit tests"

[metadata]
{lines}

[agent]
timeout_sec = {AGENT_TIMEOUT}.0

[environment]
build_timeout_sec = 600.0
cpus = 1
memory_mb = {MEMORY_MB}

[verifier]
timeout_sec = {SUITE_TIMEOUT + 60}.0
environment_mode = "separate"
"""


def write_task(task, out_dir: str, metadata: dict | None = None) -> str:
    """Write one Harbor task folder, replacing an earlier one of the same name; -> its path."""
    root = os.path.join(out_dir, slug(task["id"]))
    if os.path.isdir(root):
        if not os.path.exists(os.path.join(root, "task.toml")):
            raise FileExistsError(f"{root} exists and is not a Harbor task")
        shutil.rmtree(root)
    files = {
        "task.toml": task_toml(task, metadata or {}),
        "instruction.md": instruction(task),
        "environment/Dockerfile": DOCKERFILE_AGENT,
        "solution/solve.sh": SOLVE_SH,
        "solution/solution.py": task["solution"],
        "tests/Dockerfile": DOCKERFILE_TESTS,
        "tests/test.sh": TEST_SH,
        "tests/grade.py": GRADE,
        "tests/expected_tests.json": json.dumps(test_names(task["tests"]), indent=1) + "\n",
        "tests/test_solution.py": test_file(task["tests"]),
    }
    for name, text in files.items():
        path = os.path.join(root, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        if name.endswith(".sh"):
            os.chmod(path, 0o755)
    return root


def pick(tasks: dict, rates: dict, n: int, seed: int = 0) -> list[dict]:
    """n tasks spread over the pass-rate bands -> taskset entries. Keeps only tasks whose reference
    passes its tests and whose tests reject an empty solution."""
    rng = random.Random(seed)
    out = []
    for b, (band, lo, hi) in enumerate(BANDS):
        want = n // len(BANDS) + (b < n % len(BANDS))
        cand = [tasks[i] for i in sorted(rates) if i in tasks and lo <= rates[i]["p"] <= hi and convertible(tasks[i])]
        cand = rng.sample(cand, min(len(cand), want * 3 + 5))
        tests = [test_file(t["tests"]) for t in cand]
        ref = passes_many([(t["solution"], x) for t, x in zip(cand, tests)])
        empty = passes_many([("pass\n", x) for x in tests])
        good = [t["id"] for t, r, e in zip(cand, ref, empty) if r and not e][:want]
        if len(good) < want:
            raise RuntimeError(f"band {band}: only {len(good)} of {want} tasks usable")
        out += [{"id": i, "student_band": band, "student_pass_rate": rates[i]["p"]} for i in good]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--taskset", default="tasksets/kodcode20.json", help="which tasks to convert")
    ap.add_argument("--out", default="runs/tasks")
    ap.add_argument("--parquet", help="local copy of the KodCode parquet (default: download)")
    ap.add_argument("--draw", type=int, metavar="N", help="first draw N new tasks and write them to --taskset")
    ap.add_argument("--rates", help="with --draw: {'tasks': {id: {'p': rate}}}, e.g. datavalue's data/rl/r2_pool.json")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.draw and not a.rates:
        ap.error("--draw needs --rates")
    tasks = load_tasks(a.parquet)
    if a.draw:
        with open(a.rates) as f:
            chosen = pick(tasks, json.load(f)["tasks"], a.draw, a.seed)
        with open(a.taskset, "w") as f:
            json.dump(chosen, f, indent=1)
            f.write("\n")
    with open(a.taskset) as f:
        entries = json.load(f)
    bad = [e["id"] for e in entries if e["id"] not in tasks or not convertible(tasks[e["id"]])]
    if bad:
        ap.error(f"unknown, or needs packages outside the standard library: {bad}")
    for e in entries:
        print(write_task(tasks[e["id"]], a.out, {k: v for k, v in e.items() if k != "id"}))
    print(f"{len(entries)} tasks in {a.out}")


if __name__ == "__main__":
    main()
