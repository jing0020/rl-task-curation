"""Run Harbor jobs through its command line. Results are read with dv.harbor_results."""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
from pathlib import Path

from ..harbor_results import read_job

ROOT = Path(__file__).resolve().parents[2]


class Harbor:
    """Runs one task folder at a time through the `harbor` command."""

    def __init__(self, agent: str, model: str | None = None, agent_args: list[str] = (), concurrency: int = 4,
                 env: str = "docker"):
        self.agent, self.model, self.agent_args = agent, model, list(agent_args)
        self.concurrency, self.env = concurrency, env
        # Every trial makes Docker networks, and Docker's default address pool holds about 30.
        self.jobs = threading.Semaphore(3)

    @property
    def solver(self) -> str:
        """Pass rates and edit effects belong to one solver, so everything logged carries this name."""
        args = [a for a in self.agent_args if not a.startswith("api_base=")]
        return " ".join([self.agent.split(":")[-1], self.model or "", *args]).strip()

    def _call(self, args: list[str], job: Path) -> list[dict]:
        done = job.with_name(job.name + ".done")          # Harbor writes result.json before a job ends
        if not done.exists():
            shutil.rmtree(job, ignore_errors=True)        # what an interrupted run left behind
            job.parent.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, PYTHONPATH=str(ROOT), HARBOR_TELEMETRY="off")
            with self.jobs:
                r = subprocess.run(["harbor", *args, "-o", str(job.parent), "--job-name", job.name, "-e", self.env,
                                    "-n", str(self.concurrency), "-y"],
                                   capture_output=True, text=True, env=env)
            if r.returncode or not (job / "result.json").exists():
                raise RuntimeError(f"harbor {' '.join(args)} failed:\n{(r.stdout + r.stderr)[-3000:]}")
            done.touch()
        attempts = read_job(str(job))
        for a in attempts:
            # Harbor counts a timeout as the agent's failure. If the agent never got to say anything, the model
            # server was stuck, and that is not evidence about the task.
            if a["error"] and not a["steps"]:
                a["passed"] = None
        return attempts

    def rollouts(self, task: Path, n: int, job: Path) -> list[dict]:
        args = ["run", "-q", "-p", str(task), "-k", str(n), "--agent", self.agent]
        args += ["-m", self.model] if self.model else []
        for a in self.agent_args:
            args += ["--ak", a]
        return self._call(args, job)

    def builtin(self, task: Path, agent: str, n: int, job: Path) -> list[dict]:
        """`oracle` runs solution/solve.sh; `nop` does nothing."""
        return self._call(["run", "-q", "-p", str(task), "-k", str(n), "--agent", agent], job)

    def regrade(self, task: Path, source: Path, job: Path) -> list[dict]:
        """Grade the answers recorded in job `source` with the tests in `task`. No model calls."""
        return self._call(["job", "regrade", str(source), "-p", str(task)], job)
