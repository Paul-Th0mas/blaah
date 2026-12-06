"""Cross-platform calendar integration: local .ics files (Windows + macOS), macOS EventKit, or Windows Outlook."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..config import CalendarCfg, PROJECT_ROOT

HELPER_DIR = PROJECT_ROOT / "helpers" / "macos" / "calendar"
HELPER_SRC = HELPER_DIR / "main.swift"
HELPER_PLIST = HELPER_DIR / "Info.plist"
HELPER_BIN = HELPER_DIR / "build" / "calendar"

EARLY = 10 * 60
LOOK = 6 * 3600
CALL_LINK = re.compile(
    r"(zoom\.us/|meet\.google\.com/|teams\.microsoft\.com/|teams\.live\.com/|webex\.com/|whereby\.com/|around\.co/)",
    re.I,
)
NOT_PEOPLE = re.compile(r"(resource\.calendar\.google\.com|@group\.calendar|^(conf|room|meeting-?room)[-.])", re.I)

_WINDOWS_TZ_MAP = {
    "UTC": "UTC",
    "GMT Standard Time": "Europe/London",
    "W. Europe Standard Time": "Europe/Berlin",
    "Central Europe Standard Time": "Europe/Budapest",
    "Romance Standard Time": "Europe/Paris",
    "Eastern Standard Time": "America/New_York",
    "Central Standard Time": "America/Chicago",
    "Mountain Standard Time": "America/Denver",
    "Pacific Standard Time": "America/Los_Angeles",
    "India Standard Time": "Asia/Kolkata",
    "Singapore Standard Time": "Asia/Singapore",
    "Tokyo Standard Time": "Asia/Tokyo",
    "AUS Eastern Standard Time": "Australia/Sydney",
}


class CalendarError(RuntimeError):
    pass


@dataclass
class Person:
    name: str
    email: str
    me: bool
    status: str  # accepted / declined / tentative / pending / unknown


@dataclass
class Event:
    title: str
    start: float  # epoch seconds
    end: float
    attendees: list[Person] = field(default_factory=list)
    url: str = ""
    location: str = ""
    notes: str = ""

    @property
    def has_call(self) -> bool:
        return bool(CALL_LINK.search(" ".join((self.url, self.location, self.notes))))


def parse_events(raw: str) -> list[Event]:
    try:
        data = json.loads(raw)
        return [
            Event(
                title=str(e.get("title") or ""),
                start=float(e["start"]),
                end=float(e["end"]),
                attendees=[
                    Person(
                        str(a.get("name") or ""),
                        str(a.get("email") or ""),
                        bool(a.get("me")),
                        str(a.get("status") or "unknown"),
                    )
                    for a in e.get("attendees") or []
                ],
                url=str(e.get("url") or ""),
                location=str(e.get("location") or ""),
                notes=str(e.get("notes") or ""),
            )
            for e in data
        ]
    except (ValueError, KeyError, TypeError) as e:
        raise CalendarError(f"couldn't read the calendar helper's answer ({e})") from None


def current_event(events: list[Event], now: float | None = None) -> Event | None:
    """Meeting happening now (or starting within 10 min); call-link events beat plain blocks."""
    now = time.time() if now is None else now
    live = [e for e in events if e.start - EARLY <= now < e.end]
    return min(live, key=lambda e: (not e.has_call, abs(e.start - now)), default=None)


def _name_of(p: Person) -> str:
    if p.name.strip() and "@" not in p.name:
        return " ".join(p.name.split())
    local = (p.email or p.name).split("@")[0]
    return " ".join(w.capitalize() for w in re.split(r"[._-]+", local) if w.isalpha())


def attendee_names(event: Event, user_names: list[str]) -> list[str]:
    """First names of expected attendees, excluding you and anyone who declined."""
    users = {u.lower() for u in user_names}
    full: list[str] = []
    for p in event.attendees:
        if p.me or p.status == "declined" or NOT_PEOPLE.search(p.email or p.name):
            continue
        name = _name_of(p)
        if not name or name.split()[0].lower() in users or name.lower() in users:
            continue
        if name.lower() not in {f.lower() for f in full}:
            full.append(name)
    firsts = [f.split()[0] for f in full]
    out = []
    for f, first in zip(full, firsts):
        rest = f.split()[1:]
        out.append(f"{first} {rest[-1][0]}." if firsts.count(first) > 1 and rest else first)
    return out


# ----- RFC 5545 .ics parser (works on Windows & macOS) -----
def _unfold_ics(text: str) -> list[str]:
    raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []
    for line in raw_lines:
        if line.startswith((" ", "\t")) and out:
            out[-1] += line[1:]
        else:
            out.append(line)
    return out


def _split_ics_line(line: str) -> tuple[str, str] | None:
    """Split 'PROP;PARAM="a:b":value' outside double quotes."""
    in_quotes = False
    for idx, ch in enumerate(line):
        if ch == '"':
            in_quotes = not in_quotes
        elif ch == ":" and not in_quotes:
            return line[:idx], line[idx + 1 :]
    return None


def _split_ics_params(prop: str) -> tuple[str, dict[str, str]]:
    parts: list[str] = []
    cur: list[str] = []
    in_quotes = False
    for ch in prop:
        if ch == '"':
            in_quotes = not in_quotes
            cur.append(ch)
        elif ch == ";" and not in_quotes:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    name = parts[0].upper()
    params: dict[str, str] = {}
    for p in parts[1:]:
        k, _, v = p.partition("=")
        if k:
            params[k.upper()] = v.strip('"')
    return name, params


def _resolve_tz(tzid: str) -> ZoneInfo | None:
    if not tzid:
        return None
    mapped = _WINDOWS_TZ_MAP.get(tzid, tzid)
    try:
        return ZoneInfo(mapped)
    except ZoneInfoNotFoundError:
        return None


def _parse_ics_dt(val: str, tzid: str = "") -> float | None:
    val = val.strip()
    if re.fullmatch(r"\d{8}", val):
        return None  # all-day event, skipped
    m = re.fullmatch(r"(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})(Z?)", val)
    if not m:
        return None
    y, mo, d, h, mi, s, z = m.groups()
    if z == "Z":
        dt = datetime(int(y), int(mo), int(d), int(h), int(mi), int(s), tzinfo=timezone.utc)
    else:
        tz = _resolve_tz(tzid)
        dt = datetime(int(y), int(mo), int(d), int(h), int(mi), int(s), tzinfo=tz) if tz else datetime(
            int(y), int(mo), int(d), int(h), int(mi), int(s)
        )
    return dt.timestamp()


def _ics_unescape(text: str) -> str:
    return text.replace("\\n", "\n").replace("\\,", ",").replace("\\;", ";").replace("\\\\", "\\")


def load_ics_events(path: Path, window_start: float, window_end: float) -> list[Event]:
    """Parse VEVENT entries from a local .ics file overlapping [window_start, window_end]."""
    if not path.exists():
        raise CalendarError(f"calendar file not found: {path}")
    lines = _unfold_ics(path.read_text(encoding="utf-8", errors="replace"))
    events: list[Event] = []
    stack: list[str] = []
    cur: dict | None = None
    for line in lines:
        if line.startswith("BEGIN:"):
            comp = line[6:].strip().upper()
            stack.append(comp)
            if comp == "VEVENT":
                cur = {"attendees": []}
            continue
        if line.startswith("END:"):
            comp = line[4:].strip().upper()
            if comp == "VEVENT" and cur is not None and "start" in cur and cur.get("status") != "CANCELLED":
                start = cur["start"]
                end = cur.get("end", start + 3600)
                if end >= window_start and start <= window_end:
                    events.append(
                        Event(
                            title=cur.get("title", ""),
                            start=start,
                            end=end,
                            attendees=cur["attendees"],
                            url=cur.get("url", ""),
                            location=cur.get("location", ""),
                            notes=cur.get("notes", ""),
                        )
                    )
                cur = None
            if stack and stack[-1] == comp:
                stack.pop()
            continue
        if not stack or stack[-1] != "VEVENT" or cur is None:
            continue
        split = _split_ics_line(line)
        if not split:
            continue
        prop, val = split
        key, params = _split_ics_params(prop)
        if key == "SUMMARY":
            cur["title"] = _ics_unescape(val)
        elif key == "DTSTART":
            ts = _parse_ics_dt(val, params.get("TZID", ""))
            if ts is not None:
                cur["start"] = ts
        elif key == "DTEND":
            ts = _parse_ics_dt(val, params.get("TZID", ""))
            if ts is not None:
                cur["end"] = ts
        elif key == "LOCATION":
            cur["location"] = _ics_unescape(val)
        elif key == "DESCRIPTION":
            cur["notes"] = _ics_unescape(val)[:2000]
        elif key == "URL":
            cur["url"] = val.strip()
        elif key == "STATUS":
            cur["status"] = val.strip().upper()
        elif key in ("ATTENDEE", "ORGANIZER"):
            email = re.sub(r"^mailto:", "", val.strip(), flags=re.I)
            cname = params.get("CN", "")
            partstat = params.get("PARTSTAT", "accepted" if key == "ORGANIZER" else "unknown").lower()
            status_map = {
                "accepted": "accepted",
                "declined": "declined",
                "tentative": "tentative",
                "needs-action": "pending",
            }
            status = status_map.get(partstat, "unknown")
            if not any(a.email.lower() == email.lower() and email for a in cur["attendees"]):
                cur["attendees"].append(Person(name=cname, email=email, me=False, status=status))
    return events


# ----- OS calendar fetchers -----
def _fetch_macos_events(timeout: float) -> list[Event]:
    from .sysaudio import build_swift_helper

    try:
        binary = build_swift_helper(HELPER_SRC, HELPER_PLIST, HELPER_BIN, ["EventKit", "Foundation"])
    except RuntimeError as e:
        raise CalendarError(str(e)) from None
    now = time.time()
    try:
        r = subprocess.run(
            [str(binary), str(now - LOOK), str(now + LOOK)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise CalendarError("the calendar didn't answer (is the permission prompt still open?)") from None
    if r.returncode != 0:
        raise CalendarError(r.stderr.strip().removeprefix("error: ") or "the calendar helper failed")
    return parse_events(r.stdout)


def _fetch_windows_outlook_events(timeout: float) -> list[Event]:
    """Best-effort query of classic Outlook desktop COM on Windows; raises CalendarError if absent."""
    now = time.time()
    from_epoch = int(now - LOOK)
    to_epoch = int(now + LOOK)
    ps = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "$ErrorActionPreference = 'Stop'; "
        "$ol = New-Object -ComObject Outlook.Application; "
        "$ns = $ol.GetNamespace('MAPI'); "
        "$cal = $ns.GetDefaultFolder(9); "
        "$items = $cal.Items; $items.IncludeRecurrences = $true; $items.Sort('[Start]'); "
        "$fromDt = [DateTimeOffset]::FromUnixTimeSeconds(" + str(from_epoch) + ").LocalDateTime; "
        "$toDt = [DateTimeOffset]::FromUnixTimeSeconds(" + str(to_epoch) + ").LocalDateTime; "
        "$inv = [System.Globalization.CultureInfo]::InvariantCulture; "
        "$filter = \"[End] >= '\" + $fromDt.ToString('MM/dd/yyyy hh:mm tt', $inv) + \"' AND [Start] <= '\" + $toDt.ToString('MM/dd/yyyy hh:mm tt', $inv) + \"'\"; "
        "$items = $items.Restrict($filter); "
        "$out = @(); "
        "foreach ($it in $items) { "
        "  if ($it.AllDayEvent) { continue }; "
        "  $att = @(); "
        "  foreach ($r in $it.Recipients) { "
        "    $st = switch ($r.MeetingResponseStatus) { 3 {'accepted'} 4 {'declined'} 2 {'tentative'} default {'unknown'} }; "
        "    $att += @{ name=$r.Name; email=$r.Address; me=$false; status=$st } "
        "  }; "
        "  $sEpoch = ([DateTimeOffset]$it.Start.ToUniversalTime()).ToUnixTimeSeconds(); "
        "  $eEpoch = ([DateTimeOffset]$it.End.ToUniversalTime()).ToUnixTimeSeconds(); "
        "  $body = if ($it.Body) { $it.Body } else { '' }; "
        "  $out += @{ title=$it.Subject; start=$sEpoch; end=$eEpoch; location=$it.Location; notes=$body.Substring(0, [Math]::Min(1000, $body.Length)); url=''; attendees=$att } "
        "}; "
        "ConvertTo-Json -InputObject $out -Depth 4 -Compress"
    )
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            creationflags=flags,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise CalendarError(f"Outlook calendar unavailable ({e}); set [calendar] ics_path to use an .ics file") from None
    if r.returncode != 0 or not r.stdout.strip():
        raise CalendarError("Outlook not running or unavailable; set [calendar] ics_path in config.toml if needed")
    raw = r.stdout.strip()
    if raw.startswith("{"):
        raw = f"[{raw}]"
    return parse_events(raw)


def fetch_events(cfg: CalendarCfg | None = None, timeout: float = 90.0) -> list[Event]:
    """Events from 6 h ago to 6 h ahead using .ics if configured, else OS calendar."""
    if cfg and cfg.ics_path.strip():
        now = time.time()
        return load_ics_events(Path(cfg.ics_path).expanduser(), now - LOOK, now + LOOK)
    if sys.platform == "darwin":
        return _fetch_macos_events(timeout)
    if sys.platform == "win32":
        return _fetch_windows_outlook_events(min(timeout, 12.0))
    raise CalendarError("no calendar integration configured for this OS; set [calendar] ics_path")


def meeting_now(user_names: list[str], cfg: CalendarCfg | None = None) -> tuple[Event, list[str]] | None:
    event = current_event(fetch_events(cfg))
    return (event, attendee_names(event, user_names)) if event else None


def start_prefill(
    user_names: list[str],
    enabled: bool,
    cfg: CalendarCfg | None = None,
    fetch: Callable[[list[str]], tuple[Event, list[str]] | None] | None = None,
) -> tuple[list[str] | None, str, str]:
    if not enabled:
        return None, "", ""
    loader = fetch or (lambda u: meeting_now(u, cfg))
    try:
        found = loader(user_names)
    except CalendarError as e:
        return None, "", f"Calendar: {e}"
    if not found:
        return None, "", "Nothing on your calendar right now — names from your last meeting."
    event, names = found
    when = time.strftime("%H:%M", time.localtime(event.start))
    return names, event.title, f"From your calendar: {event.title or 'untitled'} ({when})."
