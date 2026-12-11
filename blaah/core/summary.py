"""End-of-meeting wrap-up written from the whole transcript, with quote-verified action items."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Callable

from ..llm.base import LLMProvider
from .meeting import MeetingRecord, attendee_note, fmt_duration

PART_SYSTEM = """You read one part of an automatic meeting transcript and write compact notes on it.
Each line is "[time] Speaker: words" ("Speaker 2" is a voice never named). Use the speaker
label as written — NEVER assume an unnamed "Speaker N" is someone they mention in the third
person ("used by John Hope"). Words may be mis-heard; infer the meaning silently.

Output exactly these two sections, nothing else:

### Notes
- <up to 8 bullets: what was discussed, found, proposed or decided, with concrete details (names,
  numbers, dates, systems). Describing a problem is not working on it: write "X raised …", never
  "X is working on …" unless they said so. Leave out small talk and off-topic chat.>

### Commitments
<one line per piece of work someone took on or was asked to do, exactly: time | owner | task | when | quote>
- Go through the LINES THAT MAY HOLD A COMMITMENT given with the transcript; skip a line that is
  small talk or not really about doing work.
- owner = the person who said they will do it ("I'll …", "let me …"), or who was asked to do it,
  written as in the transcript. Work that was only suggested or described: "unassigned".
- time = the time of the line the quote is from; when = a deadline if one was said, else "-";
  quote = 5-15 words copied exactly from that line.
- Example: 09:15:14 | Dev | send the pricing deck to Acme | Friday | I'll send the pricing deck over by Friday
- Nothing like that in this part: write "none".
"""

PART_PROMPT = """TRANSCRIPT PART {n} of {total} ({span}):
{transcript}

LINES THAT MAY HOLD A COMMITMENT:
{candidates}

Write the notes and commitments for this part."""

FINAL_SYSTEM = """You write the wrap-up for a meeting that has just ended, from notes on each part of it,
in order. Output ONLY markdown in exactly this shape, under 250 words, no commentary:

# <a short, specific title for the meeting — max 8 words, no quotes>
**TL;DR:** <2–3 sentences>
## Decisions
- <only what was clearly agreed; or "none">
## Open questions
- <or "none">
## Topics covered
- <3–8 bullets, in order; leave out small talk>

Do not write action items, and keep who-will-do-what out of every section: that list is added
separately. A decision is something the group agreed, never "X will …". Never say someone is
working on or owns something.
"""

FINAL_PROMPT = """Meeting started {date} and lasted {duration}.

NOTES ON EACH PART:
{notes}

Write the wrap-up."""

PART_WORDS = 1200
CLOCK_SLACK = 30
MIN_MATCH = 0.6

SELF = re.compile(
    r"\b(i'll|i will|i'm going to|i am going to|i'm gonna|let me|i can (?:do|take|look|check|send|handle|get|try|own)"
    r"|will do|i'm on it|i need to|i have to|i'm working on|i am working on|i'm looking into|i'm taking)\b"
)
ASK = re.compile(
    r"\b(can you|could you|would you|will you|please|you'll|you will|you should|you need to|you have to|you can"
    r"|over to you|you take|you own|you're on)\b"
)
NOT_WORK = re.compile(
    r"\b(let me (?:know|see|think|check if i)|i'll (?:talk|see|catch|speak) (?:to |with )?you|i'll let you go)\b[^.?!]*"
)
ACCEPT = re.compile(r"\b(yes|yeah|yep|sure|okay|ok|will do|on it|got it|no problem|sounds good)\b")
NO_OWNER = {"", "-", "unassigned", "none", "nobody", "n/a", "team", "everyone", "we"}


@dataclass
class Line:
    clock: str
    who: str
    text: str


@dataclass
class Commitment:
    clock: str
    owner: str
    task: str
    when: str
    quote: str


def _norm(text: str) -> str:
    return text.lower().replace("’", "'")


def _cues(text: str) -> str:
    return NOT_WORK.sub(" ", _norm(text))


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", _norm(text))


def _seconds(clock: str) -> int | None:
    parts = clock.split(":")
    if not all(p.isdigit() for p in parts) or len(parts) not in (2, 3):
        return None
    h, m, s = ([0] if len(parts) == 2 else []) + [int(p) for p in parts]
    return h * 3600 + m * 60 + s


def _same(a: str, b: str) -> bool:
    return bool(a) and _norm(a).strip() == _norm(b).strip()


def _mentions(name: str, text: str) -> bool:
    first = _norm(name).split()[0] if name.strip() else ""
    return bool(first) and re.search(rf"\b{re.escape(first)}\b", _norm(text)) is not None


def parse_commitments(text: str) -> list[Commitment]:
    found = []
    for raw in text.splitlines():
        cells = [c.strip() for c in raw.strip().lstrip("-*• ").split("|")]
        if len(cells) not in (4, 5):
            continue
        clock = cells[0].strip("[]() ")
        if _seconds(clock) is None:
            continue
        owner, task = cells[1], cells[2]
        when, quote = (cells[3], cells[4]) if len(cells) == 5 else ("", cells[3])
        owner = "" if owner.lower() in NO_OWNER else owner
        when = "" if when.lower() in NO_OWNER else when
        quote = quote.strip().strip('"“”')
        if task and quote:
            found.append(Commitment(clock, owner, task, when, quote))
    return found


def _overlap(quote: list[str], text: str) -> float:
    left: dict[str, int] = {}
    for w in _words(text):
        left[w] = left.get(w, 0) + 1
    hits = 0
    for w in quote:
        if left.get(w, 0) > 0:
            hits += 1
            left[w] -= 1
    return hits / len(quote)


def _find_quote(c: Commitment, lines: list[Line]) -> list[int] | None:
    quote = _words(c.quote)
    if len(quote) < 2:
        return None
    at = _seconds(c.clock)
    best: tuple[float, float, list[int]] | None = None
    for i in range(len(lines)):
        for span in ([i], [i, i + 1]):
            if span[-1] >= len(lines):
                continue
            score = _overlap(quote, " ".join(lines[j].text for j in span))
            if score < MIN_MATCH:
                continue
            t = _seconds(lines[i].clock)
            off = abs(t - at) if t is not None and at is not None else 0
            near = 0.0 if off <= CLOCK_SLACK else off
            key = (-near, score + (0.01 if len(span) == 1 else 0))
            if best is None or key > best[:2]:
                best = (*key, span)
    return best[2] if best else None


def _took_it_on(owner: str, i: int, lines: list[Line]) -> bool:
    line, text = lines[i], _cues(lines[i].text)
    if _same(line.who, owner) and SELF.search(text):
        return True
    if not _same(line.who, owner) and _mentions(owner, text) and ASK.search(text):
        return True
    if _same(line.who, owner) and ACCEPT.search(text) and i > 0:
        prev = lines[i - 1]
        return not _same(prev.who, owner) and ASK.search(_cues(prev.text)) is not None
    return False


def check_commitment(c: Commitment, lines: list[Line]) -> Commitment | None:
    span = _find_quote(c, lines)
    if span is None:
        return None
    clock = lines[span[0]].clock
    if c.owner and any(_took_it_on(c.owner, i, lines) for i in span):
        return replace(c, clock=clock)
    return replace(c, clock=clock, owner="")


def render_actions(commitments: list[Commitment], user_names: list[str]) -> str:
    seen: set[tuple[str, str]] = set()
    owned, raised = [], []
    for c in commitments:
        key = (_norm(c.owner), _norm(c.task))
        if key in seen:
            continue
        seen.add(key)
        if c.owner:
            mine = any(_same(c.owner, n) for n in user_names)
            when = f" — {c.when}" if c.when else ""
            owned.append(f"- {'⚠ ' if mine else ''}{c.owner} — {c.task}{when} ({c.clock})")
        else:
            raised.append(f"- {c.task} ({c.clock})")
    md = "## Action items\n" + ("\n".join(owned) if owned else "- none") + "\n"
    if raised:
        md += "## Raised, no owner\n" + "\n".join(raised) + "\n"
    return md


def candidates(lines: list[Line]) -> list[Line]:
    return [l for l in lines if SELF.search(_cues(l.text)) or ASK.search(_cues(l.text))]


def split_parts(lines: list[Line], max_words: int = PART_WORDS) -> list[list[Line]]:
    parts: list[list[Line]] = []
    cur: list[Line] = []
    words = 0
    for line in lines:
        n = len(line.text.split())
        if cur and words + n > max_words:
            parts.append(cur)
            cur, words = [], 0
        cur.append(line)
        words += n
    if cur:
        parts.append(cur)
    return parts


def _render(lines: list[Line]) -> str:
    return "\n".join(f"[{l.clock}] {l.who}: {l.text}" if l.who else f"[{l.clock}] {l.text}" for l in lines)


def _without_section(markdown: str, heading: str) -> str:
    out, skipping = [], False
    for line in markdown.splitlines():
        if line.startswith("## "):
            skipping = line[3:].strip().lower().startswith(heading.lower())
        if not skipping:
            out.append(line)
    return "\n".join(out)


def write_summary(
    llm: LLMProvider,
    record: MeetingRecord,
    lines: list[Line],
    names: list[str],
    max_tokens: int = 600,
    on_progress: Callable[[str], None] | None = None,
) -> str:
    progress = on_progress or (lambda _m: None)
    user = names[0] if names else ""
    note = attendee_note(record.attendees, user)
    parts = split_parts(lines)
    part_notes, commitments = [], []
    for n, part in enumerate(parts, 1):
        progress(f"summary: reading part {n} of {len(parts)}…")
        prompt = note + PART_PROMPT.format(
            n=n,
            total=len(parts),
            span=f"{part[0].clock}–{part[-1].clock}",
            transcript=_render(part),
            candidates=_render(candidates(part)) or "(none found)",
        )
        text = llm.complete(PART_SYSTEM, prompt, max_tokens=max_tokens).text
        notes, _, tail = text.partition("### Commitments")
        part_notes.append(f"Part {n} ({part[0].clock}–{part[-1].clock}):\n{notes.replace('### Notes', '').strip()}")
        commitments += parse_commitments(tail)

    checked = [c for c in (check_commitment(c, lines) for c in commitments) if c is not None]

    progress("summary: writing the wrap-up…")
    prompt = note + FINAL_PROMPT.format(
        date=record.date_str, duration=fmt_duration(record.duration), notes="\n\n".join(part_notes)
    )
    text = llm.complete(FINAL_SYSTEM, prompt, max_tokens=max_tokens).text.strip()
    title, body = split_title(text)
    body = _without_section(body, "action items").strip()
    actions = render_actions(checked, names)
    if "## Open questions" in body:
        body = body.replace("## Open questions", actions + "## Open questions", 1)
    else:
        body += "\n" + actions
    heading = f"# {record.title or title or 'Meeting'}\n_{record.date_str} · {fmt_duration(record.duration)}_\n\n"
    record.path("summary.md").write_text(heading + body.strip() + "\n", encoding="utf-8")
    return title


def split_title(markdown: str) -> tuple[str, str]:
    lines = markdown.strip().splitlines()
    if lines and lines[0].startswith("# "):
        return lines[0][2:].strip().strip('"'), "\n".join(lines[1:])
    return "", markdown


def summarize_saved(
    llm: LLMProvider, record: MeetingRecord, names: list[str], on_progress: Callable[[str], None] | None = None
) -> str:
    from ..voices.tracker import load_namer
    from .ask import load_segments

    namer = load_namer(record.dir)
    lines = [Line(s.clock, namer(s.speaker) if s.speaker else "", s.text) for s in load_segments(record)]
    return write_summary(llm, record, lines, names, on_progress=on_progress)
