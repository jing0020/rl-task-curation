"""An accepted run as one task dict with the fields datavalue's scripts/rl/run_arms.py uses."""
from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path


def export(run: Path, report: dict) -> dict:
    """`report` is run/report.json of an accepted run on a task written by dv.harbor_tasks."""
    task = run / f"v{report['final']}" / "task"
    source = tomllib.loads((task / "task.toml").read_text())["metadata"]["kodcode_id"]
    question, _, tail = (task / "instruction.md").read_text().rpartition("\n\n---\n\n")
    names = re.findall(r"def (\w+)", tail)
    solution = (task / "solution/solution.py").read_text()
    sigs = []
    for n in ast.parse(solution).body:
        if isinstance(n, ast.FunctionDef) and n.name in names:
            n.body, n.decorator_list = [ast.Pass()], []
            sigs.append(ast.unparse(n).split("\n")[0])
    versions, edits, i = report["versions"], [], report["final"]
    while i:
        edits.insert(0, versions[i]["edit"])
        i = versions[i]["parent"]
    conf = versions[report["final"]]["confirm"]
    return {"id": f"{source}__{run.name}_v{report['final']}", "question": question.strip(),
            "tests": (task / "tests/test_solution.py").read_text(), "solution": solution, "signatures": sigs,
            "parent_id": source, "edits": edits, "rounds": len(versions) - 1, "solver": report["solver"],
            "confirm_passes": conf["passes"], "confirm_n": conf["n"]}
