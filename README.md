# rl-task-curation

A self-iterating method for curating RL coding tasks: run rollouts on Harbor, measure the
pass rate, and edit each task until it is in the learnable range.

## Tasks and results

| Path | Contents |
|---|---|
| `dv/kodcode.py` | Loads KodCode-Light-RL-10K at a fixed revision; local check of code against tests |
| `dv/harbor_tasks.py` | Converts KodCode tasks into Harbor task folders |
| `dv/harbor_results.py` | Reads a finished Harbor job: pass rate, failed tests, trajectory summary |
| `dv/harbor_agent.py` | Harbor agent for small models: one question, one answer, no tools |
| `tasksets/kodcode20.json` | 20 question ids, four from each band of a 0.5B student's pass rate (8 samples each, from datavalue) |
| `results/pass_rates/` | First measured pass rates: the original and the warmed-up 0.5B student |

You need Docker, Python 3.11 or newer, and Harbor (`uv tool install harbor`; checked with 0.31.0).

```bash
pip install -r requirements.txt
python -m dv.harbor_tasks --out runs/tasks
harbor run -p runs/tasks -o runs/jobs -a oracle --job-name oracle   # reference solutions: all should pass
harbor run -p runs/tasks -o runs/jobs -a claude-code -m <model> -k 8 --job-name try1
python -m dv.harbor_results runs/jobs/try1 --trials
```

From Python, `read_job("runs/jobs/try1")` gives one dict per trial, including the full
ATIF steps. `passed` is `None` when Harbor says the reward is meaningless (a
container or API failure); such trials are left out of the pass rate.

**How a task is graded.** The agent works in one container and the tests run in
another that receives only `/app/solution.py`, so the agent never sees the tests
and cannot alter the test tools. The reward is 1 when every expected test is
reported as passed. A solution that ends the process early or hangs scores 0.
The solution still runs in the same process as the tests, so code written to
attack the grader could beat it.

**Limits of this version.** Tasks needing packages outside the standard library
are skipped. The time and memory limits are guesses, marked `GUESS` in the code.

**Licence.** KodCode is CC-BY-NC-4.0. Converted tasks hold its text, hidden tests
and solutions, so they are generated locally (git ignores everything in `runs/`) and not
committed; only question ids are.
