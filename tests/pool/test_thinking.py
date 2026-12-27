import pytest

from pool.thinking import ThinkSplitter


@pytest.mark.parametrize("size", [1, 3, 7, 1000])
@pytest.mark.parametrize("text, open_, want", [
    ("<think>\nhmm</think>\n\nHello", False, ("\nhmm", "Hello")),
    ("hmm </th no</think>Hi <think> there", True, ("hmm </th no", "Hi <think> there")),
    ("  Hello <b>", False, ("", "  Hello <b>")),
    ("<thin ice", False, ("", "<thin ice")),
    ("never closed </thi", True, ("never closed </thi", "")),
])
def test_thinking_is_separated(size, text, open_, want):
    split, got = ThinkSplitter(open_), {"reasoning": "", "content": ""}
    for i in range(0, len(text), size):
        for kind, part in split.feed(text[i:i + size]):
            got[kind] += part
    for kind, part in split.end():
        got[kind] += part
    assert (got["reasoning"], got["content"]) == want
