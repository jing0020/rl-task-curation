import json
import subprocess
import sys
import tomllib

import pytest

from dv import harbor_tasks as ht

TASK = {"id": "Demo_1_I", "subset": "Demo", "difficulty": "easy", "question": "Double it.",
        "solution": "def double(x):\n    return 2 * x\n", "signatures": ["def double(x):"],
        "tests": "import pytest\n\n@pytest.mark.parametrize('x', [1, 2])\ndef test_many(x):\n"
                 "    assert double(x) == 2 * x\n\ndef test_zero():\n    assert double(0) == 0\n"}


def test_write_task(tmp_path):
    root = tmp_path / "kodcode-demo-1-i"
    assert ht.write_task(TASK, str(tmp_path), {"student_pass_rate": 0.5}) == str(root)
    conf = tomllib.loads((root / "task.toml").read_text())
    assert conf["task"]["name"] == "kodcode/kodcode-demo-1-i"
    assert conf["metadata"]["student_pass_rate"] == 0.5 and conf["metadata"]["n_tests"] == 2
    assert "`def double(x)`" in (root / "instruction.md").read_text()
    assert (root / "tests/test_solution.py").read_text().startswith("from solution import *")
    # nothing the agent's image is built from may give the answer away
    assert [p.name for p in (root / "environment").iterdir()] == ["Dockerfile"]
    ht.write_task(TASK, str(tmp_path))                       # overwrites its own output


def test_write_task_keeps_foreign_folder(tmp_path):
    (tmp_path / "kodcode-demo-1-i").mkdir()
    with pytest.raises(FileExistsError):
        ht.write_task(TASK, str(tmp_path))


def test_convertible():
    assert ht.convertible(TASK)
    assert not ht.convertible({**TASK, "solution": "import numpy\n" + TASK["solution"]})
    assert not ht.convertible({**TASK, "tests": "x = 1\n"})


@pytest.mark.parametrize("solution, reward, failed", [
    (TASK["solution"], "1", set()),
    ("def double(x):\n    return 2\n", "0", {"test_many[2]", "test_zero"}),
    ("import os\nos._exit(0)\n", "0", {"test_many", "test_zero"}),      # exit code 0, no test ran
    ("def other(x):\n    return x\n", "0", {"test_many[1]", "test_many[2]", "test_zero"}),
    (None, "0", {"test_many", "test_zero"}),
])
def test_grade(tmp_path, solution, reward, failed):
    """pytest then grade.py, as tests/test.sh runs them, with the container paths moved."""
    root, logs, app = tmp_path / "kodcode-demo-1-i", tmp_path / "logs", tmp_path / "app"
    ht.write_task(TASK, str(tmp_path))
    logs.mkdir()
    app.mkdir()
    if solution is not None:
        (app / "solution.py").write_text(solution)
    subprocess.run([sys.executable, "-m", "pytest", str(root / "tests/test_solution.py"), "-q", "-p",
                    "no:cacheprovider", f"--junitxml={logs}/junit.xml"], cwd=app, capture_output=True,
                   env={"PYTHONPATH": str(app)})
    grade = ht.GRADE.replace("/logs/verifier", str(logs)).replace("/tests/", f"{root}/tests/")
    subprocess.run([sys.executable, "-c", grade], check=True)
    assert (logs / "reward.txt").read_text().strip() == reward
    report = json.loads((logs / "tests.json").read_text())
    tests = report["tests"]
    if solution is None:
        assert "No module named 'solution'" in report["messages"]["import"]
    assert {k for k, v in tests.items() if v == "failed"} == failed
