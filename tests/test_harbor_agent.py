import pytest

pytest.importorskip("harbor")
from dv.harbor_agent import extract_code, messages  # noqa: E402


@pytest.mark.parametrize("text, code", [
    ("Here:\n```python\ndef f():\n    return 1\n```\nUse it:\n```python\nprint(f())\n```", "def f():\n    return 1\n"),
    ("```python\ndef f():\n    return", "def f():\n    return"),            # cut off at the token limit
    ("```\nx = 1\n```", "x = 1\n"),
    ("def f(): pass", "def f(): pass"),
])
def test_extract_code(text, code):
    assert extract_code(text) == code


def test_messages():
    system, user = messages("Do it.\n")
    assert system["role"] == "system" and user["content"].startswith("Do it.\nReply with")


def test_words_after_the_fence_are_not_code():
    assert extract_code("Here:\n```python code\ndef f():\n    return 1\n```\nDone.") == "def f():\n    return 1\n"
