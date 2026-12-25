"""Harbor agent for small models: one chat request, one file written.

Small models cannot drive a tool-using agent, and the project's RL setup is single-turn. This
agent sends the instruction to an OpenAI-compatible endpoint, writes the code block it gets back
to /app/solution.py, and saves an ATIF trajectory like Harbor's own agents do.

    harbor run -p <task> --agent dv.tune.chat_agent:ChatAgent -m <model name> \\
        --ak endpoint=http://localhost:8000/v1 --ak temperature=1.0

It is imported by Harbor's own Python, so it must only use Harbor and the standard library.
"""
from __future__ import annotations

import asyncio
import json
import os
import urllib.request

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities

from dv.tune.chat_agent_text import SYSTEM, extract_code

SUFFIX = "\n\nReply with the complete contents of the file in a single ```python code block."


class ChatAgent(BaseAgent):
    capabilities = AgentCapabilities(atif=True)

    def __init__(self, *args, endpoint: str = "http://localhost:8000/v1", temperature: float = 1.0,
                 max_tokens: int = 768, path: str = "/app/solution.py", **kw):
        super().__init__(*args, **kw)
        self.endpoint, self.path = endpoint.rstrip("/"), path
        self.temperature, self.max_tokens = float(temperature), int(max_tokens)

    @staticmethod
    def name() -> str:
        return "chat-agent"

    def version(self) -> str:
        return "0.1"

    async def setup(self, environment) -> None:
        pass

    def _ask(self, messages: list[dict]) -> dict:
        body = {"model": self.model_name, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens}
        req = urllib.request.Request(self.endpoint + "/chat/completions", json.dumps(body).encode(), {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ.get("CHAT_AGENT_API_KEY", "none")})
        with urllib.request.urlopen(req, timeout=280) as r:
            return json.load(r)

    async def run(self, instruction: str, environment, context) -> None:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": instruction + SUFFIX}]
        reply = await asyncio.to_thread(self._ask, messages)
        choice, usage = reply["choices"][0], reply.get("usage") or {}
        text = choice["message"]["content"] or ""
        code = self.logs_dir / "solution.py"
        code.write_text(extract_code(text) + "\n")
        await environment.exec("mkdir -p " + os.path.dirname(self.path))
        await environment.upload_file(code, self.path)
        context.n_input_tokens, context.n_output_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
        steps = [{"step_id": i + 1, "source": m["role"], "message": m["content"]} for i, m in enumerate(messages)]
        steps.append({"step_id": 3, "source": "agent", "model_name": self.model_name, "message": text,
                      "extra": {"finish_reason": choice.get("finish_reason")}})
        (self.logs_dir / "trajectory.json").write_text(json.dumps({
            "schema_version": "ATIF-v1.6", "session_id": self.session_id or "chat",
            "agent": {"name": self.name(), "version": self.version(), "model_name": self.model_name},
            "steps": steps}, indent=1))
