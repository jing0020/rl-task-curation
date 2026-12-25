"""Prompt and answer parsing, copied from datavalue's dv/codeenv.py so that answers are read the same way."""
import re

SYSTEM = "You are a helpful programming assistant."
CODE_BLOCK = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.S)


def extract_code(text: str) -> str:
    """The last fenced code block that defines something; else the whole text."""
    blocks = CODE_BLOCK.findall(text)
    if not blocks and "```" in text:               # unterminated final block
        blocks = [text.split("```", 1)[1].split("\n", 1)[-1]]
    for b in reversed(blocks):
        if re.search(r"^\s*(def|class) ", b, re.M):
            return b
    return blocks[-1] if blocks else text
