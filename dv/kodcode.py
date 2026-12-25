"""Load KodCode tasks and check code against their tests locally.

The check runs generated code in a subprocess with a time limit. That contains crashes and
infinite loops but is not a security boundary: use a disposable machine.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

DATASET = "KodCode/KodCode-Light-RL-10K"
REVISION = "dcf78a8bbba9a613b596ce993c4921a38687dfcc"
FILE = "data/train-00000-of-00001.parquet"


def load_tasks(path: str | None = None) -> dict[str, dict]:
    """-> {question_id: task}, from a local parquet file or the Hugging Face Hub."""
    import pandas as pd
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(DATASET, FILE, repo_type="dataset", revision=REVISION)
    out = {}
    for r in pd.read_parquet(path).itertuples():
        info = r.test_info if r.test_info is not None else []
        out[r.question_id] = {
            "id": r.question_id, "subset": r.subset, "difficulty": r.gpt_difficulty,
            "question": r.question, "tests": r.test, "solution": r.solution,
            "signatures": [x["function_declaration"].strip() for x in info if x.get("function_declaration")]}
    return out


def passes(code: str, tests: str, timeout: float = 20.0) -> bool:
    """True if every test in the pytest file `tests` passes against `code` as module `solution`."""
    with tempfile.TemporaryDirectory() as d:
        for name, src in (("solution.py", code), ("test_solution.py", tests)):
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                f.write(src)
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-qx", "-p", "no:cacheprovider", "test_solution.py"],
                               cwd=d, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=timeout,
                               env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0", "HOME": d})
        except subprocess.TimeoutExpired:
            return False
        return r.returncode == 0


def passes_many(pairs, workers: int = 4) -> list[bool]:
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda p: passes(*p), pairs))
