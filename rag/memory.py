from collections import deque
from typing import List, Tuple

class ConversationMemory:
    def __init__(self, max_turns: int = 12):
        self.max_turns = max_turns
        self.buf: deque[Tuple[str,str]] = deque([], maxlen=max_turns)

    def add(self, role: str, content: str):
        self.buf.append((role, content))

    def as_text(self, last_n: int = 6) -> str:
        items = list(self.buf)[-last_n:]
        lines: List[str] = []
        for r, c in items:
            lines.append(f"{r.upper()}: {c}")
        return "\n".join(lines)
