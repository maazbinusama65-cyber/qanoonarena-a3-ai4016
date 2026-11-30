"""M3: Temporal graph memory (Step 2). Rules are documented in MEMORY.md.

A small per-conversation graph whose edges carry dates:

    (matter) --occurred_on--> (2025-03-03)          label=event, turn 1
    (matter) --concerns-----> (PPC-379)              turn 3
    (matter) --involves-----> (neighbour)            turn 2
    (PPC-17) --amended_by---> (A.O., 1949, Sch.)     year=1949      (read from the official notes)

Nothing here calls a model: dates, sections, parties and corrections are found with fixed
rules (m3_parse.py), so the memory is identical for every seed and costs zero extra tokens
to write. Reading turns the graph into a short "what applied when" text: the matter date,
the section(s) in play, and for each section which amendments came before and after the
matter date (or the date the question asks about).

Only facts the USER stated are written. The bot's own answer, retrieved documents and
tool output are never stored (they live in graph state and traces).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Callable

from harness.common import Corpus

from . import m3_parse as P
from .base import Memory, MemoryRead, fit_to_budget

MAX_NOTE_CHARS = 160
MAX_TIMELINE_EVENTS = 8
_STOP = set("""a an the and or of to in on at for with from by is are was were be been it its this that these those my
our your their his her i me we you he she they them as but not no do does did have has had can could should would will
please tell about which what who when where why how any some also just very so if then than there here still already
help need needs want ask asked know told said say""".split())
_BACKREF = re.compile(r"told you|i mentioned|i said|earlier|at the start|in the beginning|my matter|my case|my situation|"
                      r"what happened|applies to my|apply to my|for this|this matter|the matter|my problem|above", re.I)
_AMEND_Q = re.compile(r"amend|changed|change|substitut|insert|repeal|omit|version|in force|original|before|after|since|"
                      r"latest|recent|when was", re.I)
_MATTER_WORDS = re.compile(r"matter|case|happen|took|taken|stole|stolen|bought|sold|signed|agreed|lent|borrowed|cheque|"
                           r"accident|dispute|problem|incident|attack|beat|threat|injur|dishonou?r", re.I)


@dataclass(frozen=True)
class Edge:
    src: str
    rel: str             # occurred_on | concerns | involves | noted | amended_by
    dst: str
    when: str = ""       # ISO date / year the edge is about ("" if timeless)
    label: str = ""      # event | fir | contract | ... | matter | note
    turn: int = 0
    active: bool = True
    retracted_turn: int = 0
    text: str = ""

    def as_item(self) -> dict:
        d = {"src": self.src, "rel": self.rel, "dst": self.dst, "turn": self.turn}
        if self.when:
            d["when"] = self.when
        if self.label:
            d["label"] = self.label
        if not self.active:
            d["retracted_turn"] = self.retracted_turn
        return d


@dataclass(frozen=True)
class SessionGraph:
    edges: tuple = ()
    focus: str = ""        # section currently in play
    last_act: str = ""     # act most recently named

    def active(self, rel: str | None = None):
        return [e for e in self.edges if e.active and (rel is None or e.rel == rel)]


_CORPUS: Corpus | None = None


def _corpus() -> Corpus:
    global _CORPUS
    if _CORPUS is None:
        _CORPUS = Corpus()
    return _CORPUS


class TemporalGraphMemory(Memory):
    code = "M3"
    backend = None   # set by the agent; unused (rule-based memory needs no model)
    seed = 13

    def __init__(self, corpus: Corpus | None = None):
        self._corpus_obj = corpus
        self.graphs: dict[str, SessionGraph] = {}

    @property
    def corpus(self) -> Corpus:
        return self._corpus_obj or _corpus()

    # ------------------------------------------------------------------ lifecycle
    def reset(self, session_id):
        self.graphs[session_id] = SessionGraph()

    # ------------------------------------------------------------------ write
    def write(self, session_id, turn, user_msg, answer, state):
        g = self.graphs.get(session_id) or SessionGraph()
        edges = list(g.edges)
        written: list[dict] = []
        correction = P.has_correction_cue(user_msg)
        question = P.is_question(user_msg)

        def add(edge: Edge):
            edges.append(edge)
            written.append(edge.as_item())

        def retract(pred, why: str):
            for i, e in enumerate(edges):
                if e.active and pred(e):
                    edges[i] = replace(e, active=False, retracted_turn=turn)
                    written.append({**e.as_item(), "retracted_turn": turn, "why": why})

        # ---- dates: only user-stated facts; questions keep only specifically labelled dates
        for d in P.find_dates(user_msg):
            if question and d.label == "date":
                continue
            label = "event" if d.label == "date" else d.label   # an unlabelled date in a statement is the event date
            if correction:
                retract(lambda e, label=label: e.rel == "occurred_on" and (e.label == label or label == "event"),
                        "date corrected")
            elif any(e.active and e.rel == "occurred_on" and e.label == label and e.when == d.iso for e in edges):
                continue
            add(Edge("matter", "occurred_on", d.iso, d.iso, label, turn, text=d.text))

        # ---- sections named by the user
        secs = P.find_sections(user_msg, self.corpus, default_act=g.last_act or None)
        focus, last_act = g.focus, g.last_act
        if secs:
            if correction and len(secs) == 1:
                retract(lambda e, s=secs[0]: e.rel == "concerns" and e.dst != s.doc_id, "section corrected")
            for s in secs:
                if not any(e.active and e.rel == "concerns" and e.dst == s.doc_id for e in edges):
                    add(Edge("matter", "concerns", s.doc_id, "", "section", turn))
                    self._add_amendment_edges(edges, s.doc_id, turn, written)
            focus, last_act = secs[-1].doc_id, secs[-1].act
        else:
            acts = P.act_in(user_msg)
            if acts:
                last_act = acts[0]

        # ---- party (who the matter involves)
        party = P.find_party(user_msg) if not question else None
        if party:
            if correction:
                retract(lambda e: e.rel == "involves", "party corrected")
            if not any(e.active and e.rel == "involves" and e.dst == party for e in edges):
                add(Edge("matter", "involves", party, "", "party", turn))

        # ---- short note of what the user said (statements only; the bot's answer is never stored)
        if not question and not (secs and len(user_msg.split()) < 6):
            label = "matter" if (turn == 1 or _MATTER_WORDS.search(user_msg)) else "note"
            text = re.sub(r"\s+", " ", user_msg).strip()[:MAX_NOTE_CHARS]
            if correction:
                label = "correction"
            if not any(e.rel == "noted" and e.text == text for e in edges):
                add(Edge("matter", "noted", f"turn{turn}", "", label, turn, text=text))

        self.graphs[session_id] = SessionGraph(tuple(edges), focus, last_act)
        return written

    def _add_amendment_edges(self, edges: list, doc_id: str, turn: int, written: list) -> None:
        if any(e.rel == "amended_by" and e.src == doc_id for e in edges):
            return
        for ev in P.amendment_events(self.corpus.get(doc_id)):
            edges.append(Edge(doc_id, "amended_by", ev.instrument[:60], str(ev.year or ""), "amendment", turn,
                              text=ev.instrument))
        n = sum(1 for e in edges if e.rel == "amended_by" and e.src == doc_id)
        written.append({"src": doc_id, "rel": "amended_by", "n_events": n, "turn": turn})

    # ------------------------------------------------------------------ read
    def read(self, session_id, query, budget_tokens, count_tokens: Callable[[str], int]) -> MemoryRead:
        g = self.graphs.get(session_id) or SessionGraph()
        corpus = self.corpus
        q_secs = P.find_sections(query, corpus, default_act=g.last_act or None)
        q_dates = P.find_dates(query)
        focus_ids = [s.doc_id for s in q_secs] or ([g.focus] if g.focus else [])
        matter_date = self._matter_date(g)
        as_of = q_dates[-1].iso if q_dates else matter_date

        # lines are listed from LEAST to MOST important: fit_to_budget keeps the last ones.
        lines: list[str] = []
        items: list[dict] = []

        for e in [e for e in g.active("noted") if e.label in ("note", "matter")][-6:]:
            lines.append(f"- user said (turn {e.turn}): {e.text}")
            items.append(e.as_item())
        tracked = [e.dst for e in g.active("concerns") if e.dst not in focus_ids]
        for sid in tracked:
            lines.append(self._one_line(sid))
            items.append({"law": sid, "role": "tracked"})
        for e in g.active("involves"):
            lines.append(f"- party involved (turn {e.turn}): {e.dst}")
            items.append(e.as_item())
        for e in g.edges:
            if not e.active and e.rel == "occurred_on":
                new = next((x for x in g.active("occurred_on") if x.label == e.label or e.label == "event"), None)
                lines.append(f"- correction: the {e.label} date {e.when} (turn {e.turn}) was withdrawn"
                             + (f"; current value {new.when} (turn {new.turn})" if new else ""))
                items.append(e.as_item())
            elif not e.active and e.rel == "concerns":
                lines.append(f"- correction: section {e.dst} was withdrawn at turn {e.retracted_turn}")
                items.append(e.as_item())
        for e in g.active("occurred_on"):
            lines.append(f"- dated fact (turn {e.turn}): {e.label} on {e.when}")
            items.append(e.as_item())
        for sid in focus_ids:
            lines.extend(self._timeline_lines(sid, as_of, matter_date, bool(q_dates)))
            items.append({"law": sid, "role": "focus", "as_of": as_of})

        header = "MATTER TIMELINE (user's own statements + official amendment notes):"
        body = fit_to_budget(lines, max(1, budget_tokens - count_tokens(header) - 2), count_tokens)
        text = f"{header}\n{body}" if body else ""
        doc_ids = [i for i in dict.fromkeys(focus_ids + tracked) if f"[{i}]" in text or f" {i} " in text + " "]
        return MemoryRead(text=text, doc_ids=doc_ids, items=items,
                          retrieval_hint=self._hint(g, query, focus_ids, bool(q_secs)))

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _matter_date(g: SessionGraph) -> str:
        dated = g.active("occurred_on")
        for lab in ("event", "contract", "date"):
            for e in reversed(dated):
                if e.label == lab:
                    return e.when
        return dated[0].when if dated else ""

    def _events(self, sid: str):
        return P.amendment_events(self.corpus.get(sid))

    def _one_line(self, sid: str) -> str:
        yrs = sorted({e.year for e in self._events(sid) if e.year})
        return f"- law {sid} tracked; amended in: {', '.join(map(str, yrs)) if yrs else 'no dated amendment notes'}"

    def _timeline_lines(self, sid: str, as_of: str, matter_date: str, query_has_date: bool) -> list[str]:
        doc = self.corpus.get(sid)
        if doc is None:
            return []
        title = (f"{P.ACT_FULL.get(doc.meta.get('act_short', ''), doc.meta.get('act', ''))}, "
                 f"section {doc.meta.get('section', '')}")
        events = self._events(sid)
        dated = [e for e in events if e.year]
        undated = [e for e in events if not e.year]
        out = [f"LAW [{sid}] {title}: " + (f"{len(events)} official amendment note(s)." if events
                                           else "no amendment notes; the text is original.")]
        shown = dated[-MAX_TIMELINE_EVENTS:]
        if len(dated) > len(shown):
            out.append(f"  ({len(dated) - len(shown)} older amendment(s) omitted)")
        by_note: dict[int, list] = {}
        for e in shown:
            by_note.setdefault(e.note_index, []).append(e)
        for evs in by_note.values():
            out.append(f"  amended {', '.join(str(x.year) for x in evs)}: {evs[0].instrument}")
        if undated:
            out.append(f"  {len(undated)} further note(s) state no year (e.g. \"{undated[0].instrument[:60]}\")")
        if dated:
            out.append(f"  latest amendment year: {dated[-1].year}")
        if as_of and dated:
            y = int(as_of[:4])
            before = sorted({e.year for e in dated if e.year <= y})
            after = sorted({e.year for e in dated if e.year > y})
            src = "date asked about" if query_has_date else "matter date"
            out.append(f"  as of {as_of} ({src}): amendments already made by then: "
                       f"{', '.join(map(str, before)) or 'none'}; made after: {', '.join(map(str, after)) or 'none'}"
                       + ("; a same-year amendment may fall before or after the exact day" if y in before else ""))
        return out

    def _hint(self, g: SessionGraph, query: str, focus_ids: list[str], explicit_section: bool) -> str:
        words: list[str] = []
        for sid in focus_ids:
            doc = self.corpus.get(sid)
            if doc is not None:
                words += [P.ACT_FULL.get(doc.meta.get("act_short", ""), ""), "section",
                          str(doc.meta.get("section", "")), sid]
        if _AMEND_Q.search(query) and focus_ids:
            words += ["Amendment", "notes", "amended"]
        if not explicit_section or _BACKREF.search(query):
            for e in g.active("noted"):
                if e.label == "matter":
                    toks = [t for t in re.findall(r"[A-Za-z]{4,}", e.text.lower()) if t not in _STOP]
                    words += toks[:12]
        return " ".join(w for w in words if w)[:400]
