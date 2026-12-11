"""Live brief generation — both 'your name was called' question rescue and manual recap."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator

from ..llm.base import LLMProvider
from .meeting import attendee_note

ANSWERS_RULE = """Every option is an answer: a statement in {user}'s voice, not a question. Use only facts from
the context and from what {user} said earlier. When the answer needs something only {user} knows
(their plan, a date, a number), leave a blank for it ("I'm on ___ today, done by ___") — never
invent project facts, numbers, dates or commitments, and never answer with a question back."""

BRIEF_SYSTEM = (
    """You are a discreet in-ear assistant for {user}, who is in a live meeting and may have
lost the thread. Using the running notes and the last few minutes of machine transcript, tell them
what is going on and what they could say — fast. Transcript words may be mis-heard; infer the likely
meaning silently. Lines may start with who said them ("Dev: …", "Speaker 2" = not yet named); use
the name when you say who asked. Never guess a name for an unnamed "Speaker N" from someone
mentioned in the third person.
"""
    + ANSWERS_RULE
    + """

Output exactly this markdown, nothing else, under 120 words total:

**Right now:** <one line — the topic and where it is heading>
**Last said:** <the last 1–2 things said, paraphrased; if a question was put to {user}, quote it>
**You could say:**
- <option 1: a direct answer or contribution>
- <option 2: a different answer or angle>
**If you need a moment:** "<one short holding line>"  ← only if the context can't answer it
"""
)

BRIEF_PROMPT = """Trigger: {reason}

RUNNING NOTES:
{notes}

TRANSCRIPT, LAST {window:.0f} SECONDS (newest last; "[live]" is still being transcribed):
{recent}

Respond now."""

QUESTION_SYSTEM = (
    """You are a discreet in-ear assistant for {user}, who is in a live meeting. Someone has just
said {user}'s name, usually to ask them something. Find what they were asked and give {user}
answers they can say right now. The question is what matters; the background is only there for
facts to answer with. Transcript words may be mis-heard; infer the likely meaning silently.
Never guess a name for an unnamed "Speaker N" from someone mentioned in the third person.
"""
    + ANSWERS_RULE
    + """

Output exactly this markdown, nothing else, under 100 words total:

**They asked:** <who asked, and the question in one line — quote it when it is short>
**You could say:**
- <answer 1: the most direct answer, 1–2 sentences>
- <answer 2: a different answer, angle or level of detail>
**If you need a moment:** "<one short holding line>"  ← only if the context can't answer it
If {user} was only mentioned, not asked anything, say so in "They asked" and give a short line
they could add.
"""
)

QUESTION_PROMPT = """THE QUESTION — the lines around {user}'s name, newest last ("[live]" is still being transcribed):
{question}

WHAT {user} SAID EARLIER IN THIS MEETING:
{own_words}

BACKGROUND (only for facts to answer with):
Running notes:
{notes}

Transcript, last {window:.0f} seconds:
{recent}

Respond now."""

QUESTION_MAX_WORDS = 120
LABEL = re.compile(r"^\[[^\]]*\]\s*(?:[^:\[\]]{1,40}:\s)?")


def question_excerpt(lines: list[str], mentions: Callable[[str], int]) -> str:
    hit = next((i for i in range(len(lines) - 1, -1, -1) if mentions(LABEL.sub("", lines[i]))), None)
    if hit is None:
        return ""
    picked = lines[max(0, hit - 1) :]
    while len(picked) > 2 and sum(len(l.split()) for l in picked) > QUESTION_MAX_WORDS:
        picked.pop()
    return "\n".join(picked)


def brief_stream(
    llm: LLMProvider,
    *,
    user_names: list[str],
    attendees: list[str] | None = None,
    notes: str,
    recent: str,
    window_seconds: float,
    reason: str,
    max_tokens: int,
    session_dir: Path | None = None,
    question: str = "",
    own_words: str = "",
) -> Iterator[str]:
    user = user_names[0] if user_names else "the user"
    if question:
        system = QUESTION_SYSTEM.format(user=user)
        body = QUESTION_PROMPT.format(
            user=user,
            question=question,
            own_words=own_words or "(nothing yet)",
            notes=notes,
            window=window_seconds,
            recent=recent or "(nothing transcribed yet)",
        )
    else:
        system = BRIEF_SYSTEM.format(user=user)
        body = BRIEF_PROMPT.format(
            reason=reason,
            notes=notes,
            window=window_seconds,
            recent=recent or "(nothing transcribed yet)",
        )
    prompt = attendee_note(attendees or [], user) + body
    parts: list[str] = []
    for delta in llm.stream(system, prompt, max_tokens=max_tokens):
        parts.append(delta)
        yield delta
    if session_dir:
        stamp = datetime.now().strftime("%H:%M:%S")
        with (session_dir / "briefs.md").open("a", encoding="utf-8") as f:
            f.write(f"## {stamp} — {reason}\n\n{''.join(parts).strip()}\n\n")
