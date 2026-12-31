"""A Harbor agent that asks a model once and saves its answer: no tools, no second try.

For models too small to drive a terminal, so the pass rate reflects the task and not the agent's
command format. Any OpenAI-compatible server will do (vLLM, for example):

    PYTHONPATH=. harbor run -p runs/tasks -o runs/jobs -k 8 -a dv.harbor_agent:SingleAnswerAgent \\
        -m openai/Qwen/Qwen2.5-Coder-0.5B-Instruct --ak api_base=http://127.0.0.1:8000/v1

It runs inside Harbor's own Python environment, so it imports nothing else from this repository.
"""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import litellm
from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.models.trajectories import Agent, FinalMetrics, Metrics, Step, Trajectory

SYSTEM = "You are a helpful programming assistant."
ASK = ("\nReply with the complete contents of `/app/solution.py` in a single ```python code block. "
       "Your reply is saved to that file.")
CODE_BLOCK = re.compile(r"```[^\n`]*\n(.*?)```", re.S)      # some models write "```python code", as in ASK


def messages(instruction: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": instruction.strip() + ASK}]


def extract_code(text: str) -> str:
    """The last fenced block that defines something, else the last block, else the whole text
    (the rule datavalue's dv/codeenv.py uses, but with any words after the opening fence)."""
    blocks = CODE_BLOCK.findall(text)
    if not blocks and "```" in text:               # cut off inside the block
        blocks = [text.split("```", 1)[1].split("\n", 1)[-1]]
    for b in reversed(blocks):
        if re.search(r"^\s*(def|class) ", b, re.M):
            return b
    return blocks[-1] if blocks else text


class SingleAnswerAgent(BaseAgent):
    capabilities = AgentCapabilities(atif=True)

    def __init__(self, *args, api_base: str | None = None, temperature: float = 1.0, top_p: float = 1.0,
                 max_tokens: int = 512, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.model_name:
            raise ValueError("pass a model with -m")
        self._api_base = api_base
        self._sampling = {"temperature": float(temperature), "top_p": float(top_p), "max_tokens": int(max_tokens)}

    @staticmethod
    def name() -> str:
        return "single-answer"

    def version(self) -> str:
        return "1"

    async def setup(self, environment) -> None:
        pass

    async def run(self, instruction, environment, context) -> None:
        msgs = messages(instruction)
        # litellm's errors are ones Harbor knows, so a server failure does not count as a failed attempt
        r = await litellm.acompletion(model=self.model_name, messages=msgs, api_base=self._api_base,
                                      api_key="unused" if self._api_base else None, num_retries=2, **self._sampling)
        text, usage = r.choices[0].message.content or "", r.usage
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "solution.py"
            path.write_text(extract_code(text), encoding="utf-8")
            await environment.upload_file(path, "/app/solution.py")
        context.n_input_tokens, context.n_output_tokens = usage.prompt_tokens, usage.completion_tokens
        trajectory = Trajectory(
            session_id=self.session_id,
            agent=Agent(name=self.name(), version=self.version(), model_name=self.model_name, extra=self._sampling),
            steps=[Step(step_id=1, source="system", message=msgs[0]["content"]),
                   Step(step_id=2, source="user", message=msgs[1]["content"]),
                   Step(step_id=3, source="agent", message=text, llm_call_count=1,
                        metrics=Metrics(prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens),
                        extra={"finish_reason": r.choices[0].finish_reason})],
            final_metrics=FinalMetrics(total_prompt_tokens=usage.prompt_tokens,
                                       total_completion_tokens=usage.completion_tokens, total_steps=3))
        (self.logs_dir / "trajectory.json").write_text(json.dumps(trajectory.to_json_dict(), indent=1))
