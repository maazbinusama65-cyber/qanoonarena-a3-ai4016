"""Deterministic text parsing for the M3 temporal memory (no model calls).

Finds three kinds of things in a user message:
  - dates  ("3 March 2025", "March 3, 2025", "2025-03-03", "03/03/2025", "March 2025", "in 2019")
  - law sections ("section 489F of the Pakistan Penal Code", "PPC-379", "s. 17 CPC")
  - correction cues ("sorry, I meant ...", "actually ...")
and turns the official amendment notes of a statute into dated amendment events.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"

ACT_NAMES = {
    "PPC": r"pakistan penal code|penal code|ppc",
    "CPC": r"code of civil procedure|civil procedure code|cpc",
    "CA": r"(?i:contract act)|\bCA\b",      # full name any case, abbreviation upper case only
    "LA": r"(?i:limitation act)|\bLA\b",
    "SRA": r"specific relief act|sra",
    "TPA": r"transfer of property act|tpa",
    "AA": r"(?i:arms act)|\bAA\b",
}
ACT_FULL = {
    "PPC": "Pakistan Penal Code, 1860", "CPC": "Code of Civil Procedure, 1908",
    "CA": "Contract Act, 1872", "LA": "Limitation Act, 1908",
    "SRA": "Specific Relief Act, 1877", "TPA": "Transfer of Property Act, 1882", "AA": "Arms Act, 1878",
}

_D_DMY = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON}\.?,?\s+(\d{{4}})\b", re.I)
_D_MDY = re.compile(rf"\b{_MON}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I)
_D_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_D_NUM = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b")
_D_MY = re.compile(rf"\b{_MON}\.?,?\s+(\d{{4}})\b", re.I)
_D_Y = re.compile(r"\b(?:in|during|since|before|after|by|until|as of|year)\s+(\d{4})\b", re.I)

_LABELS = [  # (label, cue words) checked against the words just before the date
    ("fir", r"\bfir\b|first information|complaint|reported|report(?:ed)? to"),
    ("contract", r"contract|agreement|signed|agreed|deed|sale|lease|loan|borrow"),
    ("arrest", r"arrest|detain|custody|bail"),
    ("hearing", r"hearing|court|suit|filed|decree|judg"),
    ("event", r"happen|took place|occur|\btook\b|\btake\b|stol|taken|snatch|\blost\b|incident|committed|crime|accident|robb|theft|attack|beat|injur|died|cheque|dishonou?r"),
]

CORRECTION_CUES = re.compile(
    r"\b(sorry|i meant|i mean|correction|correct that|actually|my mistake|mistake|typo|wrong|not true|"
    r"rather than|instead|let me correct|i said .* but|should be|should have been|was not|wasn't|it was in fact)\b", re.I)

_SEC = re.compile(
    r"(?:\bsections?\b|\bsec\.?|\bs\.|\bu/s\b|§)\s*(\d{1,4}[A-Z]{0,3}(?:-[A-Z])?)"
    r"((?:\s*(?:,|and|&|or|/)\s*\d{1,4}[A-Z]{0,3}(?:-[A-Z])?)*)", re.I)
_SEC_EXTRA = re.compile(r"\d{1,4}[A-Z]{0,3}(?:-[A-Z])?", re.I)
_SEC_ID = re.compile(r"\b(PPC|CPC|CA|LA|SRA|TPA|AA)-(\d{1,4}[A-Z]{0,3}(?:-[A-Z])?)\b")

PARTY_ROLES = ("neighbour", "neighbor", "brother", "sister", "father", "mother", "cousin", "uncle", "friend", "employer",
               "landlord", "tenant", "partner", "husband", "wife", "son", "daughter", "colleague", "customer",
               "shopkeeper", "stranger", "driver", "bank", "buyer", "seller")


@dataclass(frozen=True)
class DateMention:
    iso: str            # YYYY-MM-DD, YYYY-MM or YYYY
    precision: str      # "day" | "month" | "year"
    label: str          # event | fir | contract | arrest | hearing | date
    text: str           # exact words in the message
    start: int = 0

    @property
    def year(self) -> int:
        return int(self.iso[:4])


@dataclass(frozen=True)
class SectionMention:
    doc_id: str         # e.g. "PPC-379"
    act: str
    section: str
    start: int = 0


def _label_for(msg: str, start: int) -> str:
    before = msg[max(0, start - 70):start].lower()
    for label, cue in _LABELS:
        if re.search(cue, before):
            return label
    return "date"


def _valid(y: int, m: int, d: int) -> bool:
    return 1800 <= y <= 2100 and 1 <= m <= 12 and 1 <= d <= 31


def find_dates(msg: str) -> list[DateMention]:
    found: list[DateMention] = []
    taken: list[tuple[int, int]] = []

    def free(s: int, e: int) -> bool:
        return all(e <= a or s >= b for a, b in taken)

    def add(m, iso, prec):
        if free(m.start(), m.end()):
            taken.append((m.start(), m.end()))
            found.append(DateMention(iso, prec, _label_for(msg, m.start()), m.group(0), m.start()))

    for m in _D_DMY.finditer(msg):
        d, mon, y = int(m.group(1)), MONTHS[m.group(2)[:3].lower()], int(m.group(3))
        if _valid(y, mon, d):
            add(m, f"{y:04d}-{mon:02d}-{d:02d}", "day")
    for m in _D_MDY.finditer(msg):
        mon, d, y = MONTHS[m.group(1)[:3].lower()], int(m.group(2)), int(m.group(3))
        if _valid(y, mon, d):
            add(m, f"{y:04d}-{mon:02d}-{d:02d}", "day")
    for m in _D_ISO.finditer(msg):
        y, mon, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if _valid(y, mon, d):
            add(m, f"{y:04d}-{mon:02d}-{d:02d}", "day")
    for m in _D_NUM.finditer(msg):
        d, mon, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if _valid(y, mon, d):
            add(m, f"{y:04d}-{mon:02d}-{d:02d}", "day")
    for m in _D_MY.finditer(msg):
        mon, y = MONTHS[m.group(1)[:3].lower()], int(m.group(2))
        if _valid(y, mon, 1):
            add(m, f"{y:04d}-{mon:02d}", "month")
    for m in _D_Y.finditer(msg):
        y = int(m.group(1))
        if _valid(y, 1, 1) and free(m.start(1), m.end(1)):
            taken.append((m.start(1), m.end(1)))
            found.append(DateMention(f"{y:04d}", "year", _label_for(msg, m.start()), m.group(1), m.start(1)))
    return sorted(found, key=lambda d: d.start)


def act_in(text: str) -> list[str]:
    """Acts named anywhere in text, in order of first appearance."""
    hits = []
    for code, pat in ACT_NAMES.items():
        m = re.search(pat, text, re.I) if code not in ("CA", "LA", "AA") else re.search(pat, text)
        if m:
            hits.append((m.start(), code))
    return [c for _, c in sorted(hits)]


def find_sections(msg: str, corpus, default_act: str | None = None) -> list[SectionMention]:
    """Sections named in msg that exist in the corpus. Unknown or non-existent ids are dropped."""
    out: list[SectionMention] = []
    seen: set[str] = set()

    def push(act: str, sec: str, start: int):
        doc_id = f"{act}-{sec.upper()}"
        if doc_id not in seen and corpus.exists(doc_id):
            seen.add(doc_id)
            out.append(SectionMention(doc_id, act, sec.upper(), start))

    for m in _SEC_ID.finditer(msg):
        push(m.group(1), m.group(2), m.start())
    for m in _SEC.finditer(msg):
        secs = [m.group(1)] + _SEC_EXTRA.findall(m.group(2) or "")
        window = msg[m.end(): m.end() + 90]
        near = act_in(window)
        acts_msg = act_in(msg)
        for sec in secs:
            if near:
                act = near[0]
            else:
                cands = [a for a in ACT_NAMES if corpus.exists(f"{a}-{sec.upper()}")]
                if len(cands) == 1:
                    act = cands[0]
                elif acts_msg and any(a in cands for a in acts_msg):
                    act = next(a for a in acts_msg if a in cands)
                elif default_act and default_act in cands:
                    act = default_act
                elif cands:
                    act = cands[0]
                else:
                    continue
            push(act, sec, m.start())
    return out


def find_party(msg: str) -> str | None:
    m = re.search(r"\b(?:my|our|the)\s+(" + "|".join(PARTY_ROLES) + r")\b", msg, re.I)
    return m.group(1).lower().replace("neighbor", "neighbour") if m else None


def has_correction_cue(msg: str) -> bool:
    return bool(CORRECTION_CUES.search(msg))


def is_question(msg: str) -> bool:
    m = msg.strip().lower()
    return m.endswith("?") or bool(re.match(
        r"(which|what|who|when|where|why|how|can|could|do|does|did|is|are|was|were|should|please (tell|explain|cite|give))\b", m))


# ----------------------------------------------------------------- amendments
_QUOTED = re.compile(r"[“\"‘].*?[”\"’]")
_WEF = re.compile(r"\((?:with effect from|w\.e\.f\.?)[^)]*\)|\bw\.e\.f\.?[^,;|)]*?\d{4}", re.I)
_YEAR = re.compile(r"\b(1[6-9]\d\d|20\d\d)\b")


@dataclass(frozen=True)
class AmendmentEvent:
    year: int | None     # None when the note states no year (e.g. "Subs. ibid.")
    instrument: str      # short snippet of the official note
    note_index: int


def amendment_notes(doc) -> list[str]:
    notes = doc.meta.get("amended_by") if doc is not None else None
    if notes:
        return [str(n) for n in notes]
    if doc is not None and "[Amendment notes:" in doc.text:
        tail = doc.text.split("[Amendment notes:", 1)[1].rsplit("]", 1)[0]
        return [n.strip() for n in tail.split(" | ") if n.strip()]
    return []


def amendment_events(doc) -> list[AmendmentEvent]:
    """Dated amendment events of a statute section, oldest year first (undated ones last)."""
    events: list[AmendmentEvent] = []
    for i, note in enumerate(amendment_notes(doc)):
        clean = _WEF.sub("", _QUOTED.sub("", note))
        snippet = re.sub(r"\s+", " ", _QUOTED.sub("", note)).strip()[:170]
        years = list(dict.fromkeys(int(y) for y in _YEAR.findall(clean)))
        if not years:
            events.append(AmendmentEvent(None, snippet, i))
            continue
        for y in years:
            events.append(AmendmentEvent(y, snippet, i))
    return sorted(events, key=lambda e: (e.year is None, e.year or 0, e.note_index))
