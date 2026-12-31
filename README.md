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

## Tuning a task into the band

`python -m dv.tune run` measures a task, has a coding agent label why attempts fail and edit the task, checks the edit
and measures again, until the pass rate is in the band (default 0.25 to 0.75). How it decides, what it learns, and results: [`docs/tuning_loop.md`](docs/tuning_loop.md).

Harder edits change the problem itself, and each hardened task is checked for being hard only because the solver overlooked the change.

With `--author manual` the loop stops at each request, and any running coding agent can answer it by following [`docs/author_agent.md`](docs/author_agent.md).

```bash
python -m dv.tune run runs/tasks/<task> runs/tune/<name> --agent claude-code --model <model> \
    --author manual --author-name claude --log runs/tune/effects.jsonl --learn-from results/tuning/*.jsonl
python -m dv.tune effects runs/tune/effects.jsonl          # what each edit type did, per solver and author
python -m dv.tune export runs/tune/* > accepted.jsonl      # accepted tasks as datavalue task dicts
```

- `--agent`, `--model`, `--ak`: who attempts the task, as for `harbor run`. For a small model behind an OpenAI-compatible
  server use `dv.harbor_agent:SingleAnswerAgent` with `--ak api_base=http://127.0.0.1:8000/v1`.
- `--author`: `manual`, `claude`, `codex`, `gemini`, or any shell command containing `{prompt}`. With `manual` the loop stops
  at each request (exit code 3); answer it as its `REQUEST.md` says and run the same command to go on. An interrupted run
  continues the same way.
- `--band LO HI`, `--variants`, `--batch`, `--max-n`, `--confirm-n`, `--max-versions`: the settings, explained in `dv/tune/loop.py`.
- `<run>/report.md` lists every version, its edit, pass count and failure labels.
