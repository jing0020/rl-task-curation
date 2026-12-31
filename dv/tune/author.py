"""How the loop talks to whichever coding agent writes the edits.

The contract is only files, so any agent (or person) can be the author. For each request the loop
makes a folder with REQUEST.md, the evidence, and for edits a copy of the task in task/. The author
does what REQUEST.md says and writes answer.json last. Nothing else is assumed about it.
"""
from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

PROMPT = "Read REQUEST.md in the current folder and do exactly what it says. Finish by writing answer.json."

# Non-interactive commands for common agents. {prompt} is filled in, already quoted.
# GUESS: the flags follow each tool's documentation and were not run as part of this prototype.
PRESETS = {
    "claude": "claude -p {prompt} --permission-mode acceptEdits --tools Read,Write,Edit,Glob,Grep",
    "codex": "codex exec --full-auto --skip-git-repo-check {prompt}",
    "gemini": "gemini --approval-mode auto_edit -p {prompt}",
}


class Waiting(Exception):
    """The author has not answered yet. Run the loop again once answer.json exists."""


class AuthorFailed(Exception):
    """The author's command itself failed, for example because it is not signed in. Asking again would not help."""


class ManualAuthor:
    """Stops the loop at each request, so an agent that is already running can answer it."""

    def __init__(self, name: str = "manual"):
        self.name = name

    def ask(self, folder: Path) -> dict:
        f = folder / "answer.json"
        if not f.exists():
            raise Waiting(str(folder))
        return read_answer(folder)


class CommandAuthor:
    """Runs a command in the request folder. `command` is a preset name or a shell command with {prompt}."""

    def __init__(self, command: str, timeout: int = 1800, name: str | None = None):
        self.name, self.command, self.timeout = name or command.split()[0], PRESETS.get(command, command), timeout

    def ask(self, folder: Path) -> dict:
        if not (folder / "answer.json").exists():
            cmd = self.command.replace("{prompt}", shlex.quote(PROMPT))
            try:
                r = subprocess.run(cmd, shell=True, cwd=folder, capture_output=True, text=True,
                                   timeout=self.timeout, stdin=subprocess.DEVNULL)
            except subprocess.TimeoutExpired:
                raise BadAnswer(f"the author did not finish within {self.timeout} s") from None
            (folder / "author.log").write_text(r.stdout + r.stderr)
            if r.returncode and not (folder / "answer.json").exists():
                raise AuthorFailed(f"`{self.name}` exited with {r.returncode}: {(r.stdout + r.stderr).strip()[-500:]}")
        return read_answer(folder)


class BadAnswer(Exception):
    """The author's answer cannot be used; the message says why and is sent back to the author."""


def read_answer(folder: Path) -> dict:
    try:
        a = json.loads((folder / "answer.json").read_text())
    except FileNotFoundError:
        raise BadAnswer("answer.json was not written") from None
    except ValueError as e:
        raise BadAnswer(f"answer.json is not valid JSON: {e}") from None
    if not isinstance(a, dict):
        raise BadAnswer("answer.json must hold one JSON object")
    return a
