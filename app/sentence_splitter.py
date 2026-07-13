import re


_SENTENCE_END = re.compile(r"[。！？!?；;\n]")
_SOFT_BREAKS = "，,、：: "


class SentenceSplitter:
    """Incrementally split streamed text into TTS-sized sentences."""

    def __init__(self, max_chars: int = 80) -> None:
        self.max_chars = max_chars
        self._buffer = ""

    def feed(self, text: str) -> list[str]:
        self._buffer += text
        ready: list[str] = []

        while self._buffer:
            match = _SENTENCE_END.search(self._buffer)
            if match and match.end() <= self.max_chars:
                ready.append(self._take(match.end()))
                continue

            if len(self._buffer) < self.max_chars:
                break

            split_at = self._soft_split_index()
            ready.append(self._take(split_at))

        return [item for item in ready if item]

    def flush(self) -> str:
        return self._take(len(self._buffer))

    def _soft_split_index(self) -> int:
        window = self._buffer[: self.max_chars]
        candidates = [window.rfind(char) for char in _SOFT_BREAKS]
        split_at = max(candidates) + 1
        if split_at < self.max_chars // 2:
            split_at = self.max_chars
        return split_at

    def _take(self, end: int) -> str:
        value = self._buffer[:end].strip()
        self._buffer = self._buffer[end:]
        return value
