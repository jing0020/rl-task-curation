import json

from dv.harbor_results import read_job, summarize_tasks, wilson


def trial(job, name, result, tests=None, junit=None, trajectories=None):
    d = job / name
    (d / "verifier").mkdir(parents=True)
    (d / "agent").mkdir()
    (d / "result.json").write_text(json.dumps({"trial_name": name, "task_name": "o/t", **result}))
    if tests:
        (d / "verifier/tests.json").write_text(json.dumps({"tests": tests, "messages": {}}))
    if junit:
        (d / "verifier/junit.xml").write_text(junit)
    for file, t in (trajectories or {}).items():
        (d / "agent" / file).write_text(json.dumps(t))


def ok(reward):
    return {"verifier_result": {"rewards": {"reward": reward}}, "exception_info": None, "reward_valid": True}


def test_read_job(tmp_path):
    first = {"agent": {"name": "a", "model_name": "m"}, "continued_trajectory_ref": "trajectory.cont-1.json",
             "steps": [{"source": "user", "message": "task"},
                       {"source": "agent", "message": "try", "tool_calls": [{"function_name": "bash"}]}]}
    second = {"agent": {"name": "a"}, "final_metrics": {"total_prompt_tokens": 7},
              "steps": [{"source": "agent", "message": "try", "is_copied_context": True},
                        {"source": "agent", "message": [{"type": "text", "text": "all done"}]}]}
    trial(tmp_path, "t1", ok(1.0), {"test_a": "passed"},
          trajectories={"trajectory.json": first, "trajectory.cont-1.json": second})
    trial(tmp_path, "t2", ok(0.0), junit='<testsuite><testcase name="test_a"><failure message="no"/></testcase>'
                                         '<testcase name="test_b"/></testsuite>')
    # an agent that ran out of time failed; a container that never started says nothing
    trial(tmp_path, "t3", {**ok(0.0), "exception_info": {"exception_type": "AgentTimeoutError", "exception_message": ""}},
          {"test_a": "failed"})
    trial(tmp_path, "t4", {"verifier_result": None, "reward_valid": False, "exception_info": {
        "exception_type": "EnvironmentStartTimeoutError", "exception_message": "slow"}})
    (tmp_path / "t5").mkdir()                                # still running: no result.json yet

    trials = read_job(str(tmp_path))
    assert [t["passed"] for t in trials] == [True, False, False, None]
    assert trials[0]["trajectory"] == {"agent": "a", "model": "m", "agent_steps": 2, "tool_calls": {"bash": 1},
                                       "prompt_tokens": 7, "completion_tokens": None, "cost_usd": None,
                                       "last_message": "all done"}
    assert trials[1]["tests"] == {"test_a": "failed", "test_b": "passed"}
    assert trials[1]["trajectory"] is None and trials[1]["steps"] == []
    assert trials[3]["error"] == "EnvironmentStartTimeoutError: slow"

    [task] = summarize_tasks(trials)
    assert (task["passed"], task["counted"], task["not_counted"]) == (1, 3, 1)
    assert task["failed_tests"] == {"test_a": 2}


def test_wilson():
    lo, hi = wilson(2, 8)
    assert round(lo, 2) == 0.07 and round(hi, 2) == 0.59
    assert wilson(0, 0) == (0.0, 1.0)
