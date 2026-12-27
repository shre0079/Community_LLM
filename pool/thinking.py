"""Tells a model's thinking from its answer."""


class ThinkSplitter:
    """Separates a model's <think> part from its answer, even when the tags arrive in pieces."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self, thinking: bool = False):
        self.thinking, self._rest, self._fresh, self._trim = thinking, "", True, False

    def feed(self, text: str) -> list[tuple[str, str]]:
        text, out = self._rest + text, []
        if self._trim:  # the blank lines between thinking and answer
            text = text.lstrip("\n")
            self._trim = not text
        while text:
            tag = self.CLOSE if self.thinking else self.OPEN
            # A reply may open with <think>. Later on, the word is part of the answer.
            if not self.thinking and not self._fresh:
                out.append(("content", text))
                text = ""
                break
            if not self.thinking:
                start = text.lstrip()
                if start.startswith(tag):
                    self.thinking, self._fresh, text = True, False, start[len(tag):]
                    continue
                if tag.startswith(start):
                    break
                self._fresh = False
                continue
            before, found, after = text.partition(tag)
            if found:
                out.append(("reasoning", before))
                self.thinking, self._fresh, text = False, False, after.lstrip("\n")
                self._trim = not text
                continue
            keep = next((n for n in range(len(tag) - 1, 0, -1) if text.endswith(tag[:n])), 0)
            out.append(("reasoning", text[: len(text) - keep]))
            text = text[len(text) - keep:]
            break
        self._rest = text
        return [(kind, part) for kind, part in out if part]

    def end(self) -> list[tuple[str, str]]:
        rest, self._rest = self._rest, ""
        return [("reasoning" if self.thinking else "content", rest)] if rest else []
