"""Do per-test results tell a nearly solved task from a hopeless one when no attempt has passed?

    python scripts/check_per_test_signal.py <datavalue checkout> [--parquet kodcode.parquet]

Uses the 24,000 saved answers in datavalue's data/rl/r2_pool (3,000 KodCode tasks, 8 answers each from its
warm-2 0.5B model). Takes tasks whose first 4 answers all failed, runs those answers test by test, and
compares the share of tests passed with how often the last 4 answers passed. It then fits the
pseudo-pass used by dv.tune.policy.level at 0 passes. Runs model-written code: use a throwaway machine.
"""
import argparse
import gzip
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dv.kodcode import load_tasks  # noqa: E402

CODE_BLOCK = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.S)


def extract_code(text: str) -> str:
    """The rule datavalue's dv/codeenv.py uses: the last block that defines something, else the whole text."""
    blocks = CODE_BLOCK.findall(text) or [t.split("\n", 1)[-1] for t in text.split("```", 1)[1:]]
    return next((b for b in reversed(blocks) if re.search(r"^\s*(def|class) ", b, re.M)), blocks[-1] if blocks else text)


# One interpreter per task runs its 4 answers, each in a forked child that reports the share of tests passed.
RUNNER = r'''
import json, os, resource, signal, sys, types
job = json.load(open("job.json"))
for code in job["codes"]:
    r, w = os.pipe()
    if os.fork() == 0:
        signal.alarm(5)
        null = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(null, fd)
        share = 0.0
        try:
            mod = types.ModuleType("solution"); sys.modules["solution"] = mod
            exec(compile(code, "solution.py", "exec"), mod.__dict__)
            ns = dict(mod.__dict__)
            exec(compile(job["tests"], "tests.py", "exec"), ns)
            tests = [f for n, f in ns.items() if n.startswith("test") and callable(f)]
            ok = 0
            for f in tests:
                try:
                    f(); ok += 1
                except BaseException:
                    pass
            share = ok / len(tests)
        except BaseException:
            pass
        os.write(w, str(share).encode()); os._exit(0)
    os.close(w); os.wait()
    print(float(os.read(r, 40) or 0)); os.close(r)
'''


def shares(codes: list[str], tests: str) -> list[float]:
    with tempfile.TemporaryDirectory() as d:
        Path(d, "job.json").write_text(json.dumps({"codes": codes, "tests": tests}))
        out = subprocess.run([sys.executable, "-I", "-c", RUNNER], cwd=d, capture_output=True, text=True,
                             preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30)),
                             env={"PATH": os.environ.get("PATH", "")}).stdout.split()
    return ([float(x) for x in out] + [0.0] * len(codes))[:len(codes)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("datavalue", type=Path)
    ap.add_argument("--parquet")
    a = ap.parse_args()
    tasks = load_tasks(a.parquet)
    rows = [json.loads(x) for f in sorted(a.datavalue.glob("data/rl/r2_pool/*.jsonl.gz")) for x in gzip.open(f, "rt")]
    rows = [r for r in rows if not any(r["rewards"][:4]) and r["id"] in tasks
            and not re.search(r"def test\w*\([^)]|import pytest", tasks[r["id"]]["tests"])]
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        got = ex.map(lambda r: shares([extract_code(c) for c in r["completions"][:4]], tasks[r["id"]]["tests"]), rows)
        near = np.array([np.mean(g) for g in got])
    later = np.array([np.mean(r["rewards"][4:]) for r in rows])
    print(f"{len(rows)} tasks with 0 of 4 passed\n\n| Tests passed by those 4 | Tasks | Any pass in the next 4 | "
          "Pass rate in the next 4 |\n|---|---|---|---|")
    for lo, hi in ((0, .01), (.01, .25), (.25, .5), (.5, .75), (.75, 1.01)):
        m = (near >= lo) & (near < hi)
        print(f"| {lo:.0%} to {min(hi, 1):.0%} | {m.sum()} | {np.mean(later[m] > 0):.1%} | {later[m].mean():.1%} |")

    def loss(t):
        p = np.clip((t[0] + t[1] * near) / 5, 1e-4, 0.99)       # (0 passes + pseudo-pass) / (4 attempts + 1)
        return -np.sum(4 * later * np.log(p) + 4 * (1 - later) * np.log(1 - p))
    best = minimize(loss, [0.2, 0.1], method="Nelder-Mead").x
    print(f"\npseudo-pass at 0 passes = {best[0]:.2f} + {best[1]:.2f} * near")


if __name__ == "__main__":
    main()
