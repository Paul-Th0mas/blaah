"""User name mention detection with fuzzy matching, intro suppression, and cooldown."""

from __future__ import annotations

import difflib
import re
import time

FUZZY_MIN_LEN = 4
FUZZY_RATIO = 0.85


class NameDetector:
    """Fires when one of the user's names appears in text, with a cooldown."""

    def __init__(self, names: list[str], cooldown_seconds: float):
        self.names = sorted({n.strip() for n in names if n.strip()}, key=len, reverse=True)
        self.cooldown = cooldown_seconds
        alt = "|".join(re.escape(n) for n in self.names)
        self._exact = re.compile(r"\b(?:" + alt + r")\b", re.IGNORECASE) if self.names else None
        self._intro = (
            re.compile(
                rf"\bmy name is\s+(?:{alt})\b"
                rf"|\b(?:i'm|i am)\s+(?:{alt})\b(?!')"
                rf"|\bthis is\s+(?:{alt})(?=\s*(?:[,.!]|$|\s+(?:from|here|speaking|with|on)\b))"
                rf"|(?:^|(?<=[,.!?]))\s*(?:{alt})\s+(?:here|speaking)\b(?!')",
                re.IGNORECASE,
            )
            if self.names
            else None
        )
        self._fuzzy = [n.lower() for n in self.names if len(n) >= FUZZY_MIN_LEN]
        self.last_fired = 0.0

    def check(self, text: str, now: float | None = None) -> str | None:
        """Return matched name if present and cooldown has passed; `now` is epoch seconds."""
        ts = time.time() if now is None else now
        if not self._exact or not text or ts - self.last_fired < self.cooldown:
            return None
        assert self._intro is not None
        hit = self._match(self._intro.sub(" ", text))
        if hit:
            self.last_fired = ts
        return hit

    def count(self, text: str) -> int:
        if not self._exact or not text:
            return 0
        assert self._intro is not None
        text = self._intro.sub(" ", text)
        fuzzy = sum(
            1
            for word in re.findall(r"[A-Za-z']+", text)
            if not self._exact.fullmatch(word) and self._sounds_like(word)
        )
        return len(self._exact.findall(text)) + fuzzy

    def _match(self, text: str) -> str | None:
        assert self._exact is not None
        m = self._exact.search(text)
        if m:
            return m.group(0)
        return next((word for word in re.findall(r"[A-Za-z']+", text) if self._sounds_like(word)), None)

    def _sounds_like(self, word: str) -> bool:
        w = word.lower()
        return any(difflib.SequenceMatcher(None, w, name).ratio() >= FUZZY_RATIO for name in self._fuzzy)
