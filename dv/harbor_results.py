"""Read a finished Harbor job: pass rate per task, which tests failed, and what the agent did.

    python -m dv.harbor_results jobs/<job>                 # one line per task
    python -m dv.harbor_results jobs/<job> --trials        # plus one summary per trial
    python -m dv.harbor_results jobs/<job> --json out.json

Reads Harbor's own files (checked against Harbor 0.31.0): each trial folder's result.json,
verifier/ and agent/trajectory.json, which is in Harbor's ATIF format.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict


def _load(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def read_tests(verifier_dir: str) -> tuple[dict, dict]:
    """-> ({test: "passed" | "failed"}, {test: message}). Uses tests.json as written by our grade.py,
    else any JUnit report in the folder."""
    d = _load(os.path.join(verifier_dir, "tests.json"))
    if d:
        return d["tests"], d.get("messages", {})
    tests, messages = {}, {}
    names = sorted(os.listdir(verifier_dir)) if os.path.isdir(verifier_dir) else []
    for name in (n for n in names if n.endswith(".xml")):
        try:
            cases = list(ET.parse(os.path.join(verifier_dir, name)).iter("testcase"))
        except ET.ParseError:
            continue
        for case in cases:
            test = case.get("name", "")
            bad = [x for x in case if x.tag in ("failure", "error", "skipped")]
            if tests.get(test) != "failed":
                tests[test] = "failed" if bad else "passed"
            if bad:
                messages[test] = (bad[0].get("message") or bad[0].text or "")[:500]
    return tests, messages


def read_trajectory(agent_dir: str) -> dict | None:
    """The agent's trajectory, with continuation files joined on -> {agent, steps, final_metrics}.
    None if the agent wrote none (the oracle does not)."""
    name, seen, out = "trajectory.json", set(), None
    while name and name not in seen:
        seen.add(name)
        t = _load(os.path.join(agent_dir, os.path.basename(name)))
        if t is None:
            break
        steps = [s for s in t["steps"] if not s.get("is_copied_context")]
        if out is None:
            out = {"agent": t["agent"], "steps": steps, "final_metrics": t.get("final_metrics") or {}}
        else:                                      # totals are cumulative, so the last file's stand
            out["steps"] += steps
            out["final_metrics"] = t.get("final_metrics") or out["final_metrics"]
        name = t.get("continued_trajectory_ref")
    return out


def _text(content) -> str:
    if isinstance(content, list):
        content = " ".join(p.get("text") or "" for p in content)
    return " ".join((content or "").split())


def summarize_trajectory(traj: dict | None) -> dict | None:
    """Counts and the agent's closing words. Mechanical: no model reads the trajectory."""
    if traj is None:
        return None
    steps = [s for s in traj["steps"] if s["source"] == "agent"]
    tools = Counter(c["function_name"] for s in steps for c in s.get("tool_calls") or [])
    m = traj["final_metrics"]
    said = [t for t in (_text(s["message"]) for s in steps) if t]
    return {"agent": traj["agent"]["name"], "model": traj["agent"].get("model_name"),
            "agent_steps": len(steps), "tool_calls": dict(tools),
            "prompt_tokens": m.get("total_prompt_tokens"), "completion_tokens": m.get("total_completion_tokens"),
            "cost_usd": m.get("total_cost_usd"), "last_message": said[-1][:300] if said else ""}


def read_trial(path: str) -> dict | None:
    """One trial folder, or None if Harbor has not finished it."""
    r = _load(os.path.join(path, "result.json"))
    if r is None:
        return None
    exc = r.get("exception_info") or {}
    rewards = (r.get("verifier_result") or {}).get("rewards") or {}
    # Harbor decides which errors are the agent's own (a timeout is a failure) and which make the
    # reward meaningless (container, network or API trouble). The latter must not count.
    valid = r.get("reward_valid", bool(rewards) and not exc) and "reward" in rewards
    tests, messages = read_tests(os.path.join(path, "verifier"))
    traj = read_trajectory(os.path.join(path, "agent"))
    error = f"{exc['exception_type']}: {exc['exception_message']}"[:500] if exc else None
    return {"trial": r["trial_name"], "task": r["task_name"], "path": path,
            "passed": rewards["reward"] >= 1 if valid else None,
            "error": error or (None if valid else "no reward"),
            "tests": tests, "test_messages": messages,
            "steps": traj["steps"] if traj else [], "trajectory": summarize_trajectory(traj)}


def read_job(job_dir: str) -> list[dict]:
    """One dict per finished trial: trial, task, path, passed (True, False, or None when the trial
    must not count), error, tests, test_messages, steps (ATIF) and trajectory (summary)."""
    if not os.path.isdir(job_dir):
        raise NotADirectoryError(job_dir)
    trials = (read_trial(e.path) for e in sorted(os.scandir(job_dir), key=lambda e: e.name) if e.is_dir())
    return [t for t in trials if t]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a pass rate; stays sensible at 0/n and n/n."""
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def summarize_tasks(trials: list[dict]) -> list[dict]:
    """One dict per task. pass_rate is None when no trial counts."""
    groups = defaultdict(list)
    for t in trials:
        groups[t["task"]].append(t)
    out = []
    for task, ts in sorted(groups.items()):
        counted = [t for t in ts if t["passed"] is not None]
        k, n = sum(t["passed"] for t in counted), len(counted)
        failed = Counter(name for t in counted for name, s in t["tests"].items() if s == "failed")
        out.append({"task": task, "passed": k, "counted": n, "not_counted": len(ts) - n,
                    "pass_rate": k / n if n else None, "interval95": wilson(k, n),
                    "failed_tests": dict(failed.most_common())})
    return out


def _trial_line(t: dict) -> str:
    verdict = {True: "PASS", False: "FAIL", None: "NOT COUNTED"}[t["passed"]]
    line = f"{t['trial']}  {verdict}"
    if t["error"]:
        line += f"\n    error: {t['error'].splitlines()[0]}"
    for name, m in t["test_messages"].items():
        if name not in t["tests"]:                 # e.g. the test file could not be imported
            line += f"\n    before the tests: {_text(m)[:160]}"
    for name, s in t["tests"].items():
        if s == "failed" and t["passed"] is not True:
            line += f"\n    failed: {name}: {_text(t['test_messages'].get(name))[:160]}"
    s = t["trajectory"]
    if s is None:
        return line + "\n    trajectory: none written"
    tools = ", ".join(f"{k} x{v}" for k, v in s["tool_calls"].items()) or "none"
    return (line + f"\n    trajectory: {s['agent_steps']} agent steps; tools: {tools}; "
            f"tokens: {s['prompt_tokens']} in, {s['completion_tokens']} out"
            f"\n    last message: {s['last_message'][:200]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("job_dir")
    ap.add_argument("--trials", action="store_true", help="also print one summary per trial")
    ap.add_argument("--json", metavar="FILE", help="write tasks and trials (with full steps) as JSON")
    a = ap.parse_args()
    trials = read_job(a.job_dir)
    tasks = summarize_tasks(trials)
    print(f"{'task':<44} {'passed':>8} {'rate':>5}  {'95% interval':<12}  failed tests")
    for t in tasks:
        rate = "-" if t["pass_rate"] is None else f"{t['pass_rate']:.2f}"
        lo, hi = t["interval95"]
        failed = ", ".join(f"{k} x{v}" for k, v in t["failed_tests"].items()) or "-"
        skipped = f"  ({t['not_counted']} not counted)" if t["not_counted"] else ""
        print(f"{t['task']:<44} {t['passed']:>4}/{t['counted']:<3} {rate:>5}  {lo:.2f} to {hi:.2f}  {failed}{skipped}")
    if a.trials:
        print("\n" + "\n".join(_trial_line(t) for t in trials))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"tasks": tasks, "trials": trials}, f, indent=1)


if __name__ == "__main__":
    main()
