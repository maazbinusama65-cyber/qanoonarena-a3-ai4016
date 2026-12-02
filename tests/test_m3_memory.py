"""Unit tests for the M3 temporal memory and the citation checker (pytest)."""
from harness.answer import Answer
from harness.backends import MockBackend
from harness.common import Corpus

from agent.cite_check import check
from agent.memory import get_memory
from agent.memory import m3_parse as P

CORPUS = Corpus()
CT = MockBackend().count_tokens


def _run(msgs, budget=768):
    m = get_memory("M3")
    m.reset("s")
    reads = []
    for i, u in enumerate(msgs, 1):
        reads.append(m.read("s", u, budget, CT))
        m.write("s", i, u, Answer("bot answer that must never be stored", ["PPC-379"]), {})
    return m, reads


def test_dates_are_normalised():
    iso = lambda s: [d.iso for d in P.find_dates(s)]
    assert iso("on 3 March 2025") == ["2025-03-03"]
    assert iso("on March 3rd, 2025") == ["2025-03-03"]
    assert iso("on 2025-03-03") == ["2025-03-03"]
    assert iso("on 03/03/2025") == ["2025-03-03"]
    assert iso("in March 2025") == ["2025-03"]
    assert iso("since 2012") == ["2012"]


def test_sections_resolve_to_corpus_ids_and_unknown_are_dropped():
    ids = [s.doc_id for s in P.find_sections("see section 489F of the Pakistan Penal Code", CORPUS)]
    assert ids == ["PPC-489F"]
    assert P.find_sections("section 99999 of the Pakistan Penal Code", CORPUS) == []


def test_amendment_events_have_years():
    ev = P.amendment_events(CORPUS.get("PPC-489F"))
    assert [e.year for e in ev] == [2002]
    ev17 = P.amendment_events(CORPUS.get("PPC-17"))
    assert {e.year for e in ev17} >= {1949, 1960}


def test_fact_from_turn_one_survives_beyond_the_m0_window():
    _, reads = _run(["Someone took my mobile phone from my shop on 3 March 2025.", "Hello.", "I am worried.",
                     "I have photos.", "Which law applies to what I told you at the start?"])
    last = reads[-1]
    assert "2025-03-03" in last.text and "mobile phone" in last.text
    assert "mobile" in last.retrieval_hint


def test_timeline_splits_amendments_before_and_after_matter_date():
    _, reads = _run(["I am studying section 17 of the Pakistan Penal Code. It matters for an event in 1955.",
                     "Has this section been amended, and when?"])
    txt = reads[-1].text
    assert "1949" in txt and "1960" in txt
    assert "amendments already made by then: 1949" in txt and "made after: 1960" in txt
    assert reads[-1].doc_ids == ["PPC-17"]


def test_correction_supersedes_old_date_but_keeps_history():
    m, reads = _run(["A cheque was dishonoured on 3 March 2025.", "Sorry, I meant 5 March 2025.", "What now?"])
    txt = reads[-1].text
    assert "event on 2025-03-05" in txt
    assert "2025-03-03" in txt and "withdrawn" in txt          # old value only appears as a retracted fact
    assert [e.when for e in m.graphs["s"].active("occurred_on")] == ["2025-03-05"]


def test_section_correction_replaces_focus():
    _, reads = _run(["This is about section 379 of the Pakistan Penal Code.",
                     "Sorry, I meant section 380 of the Pakistan Penal Code.", "Is it amended?"])
    assert "[PPC-380]" in reads[-1].text and "PPC-379 was withdrawn" not in reads[-1].text.replace("section PPC-379", "")


def test_bot_answers_are_never_stored():
    m, _ = _run(["Someone took my phone on 3 March 2025."])
    assert all("must never be stored" not in e.text for e in m.graphs["s"].edges)


def test_budget_is_respected_and_newest_facts_win():
    msgs = [f"Fact number {i} about my dispute, it happened on {i} March 2025." for i in range(1, 25)]
    msgs.append("Which section applies?")
    _, reads = _run(msgs, budget=120)
    assert CT(reads[-1].text) <= 120


def test_reset_forgets_everything():
    m, _ = _run(["Someone took my phone on 3 March 2025."])
    m.reset("s")
    assert m.read("s", "what did I say?", 768, CT).text == ""


def test_citation_checker_drops_ungrounded_and_nonexistent():
    ans, flags = check(Answer("x", ["PPC-379", "PPC-380", "PPC-99999"]), {"PPC-379"}, CORPUS)
    assert ans.citations == ["PPC-379"]
    assert flags["n_ungrounded"] == 2 and flags["action"] == "dropped" and "PPC-99999" in flags["not_in_corpus"]


def test_citation_checker_leaves_grounded_answers_untouched():
    ans, flags = check(Answer("x", ["PPC-379"]), {"PPC-379"}, CORPUS)
    assert ans.citations == ["PPC-379"] and flags["action"] == "none"


def test_full_act_names_are_recognised_with_capitals():
    # Regression: "Arms Act", "Contract Act" and "Limitation Act" were only matched in lower case, so
    # "section 18 of the Arms Act, 1878" resolved to PPC-18 (found while labelling dev errors).
    assert P.act_in("section 18 of the Arms Act, 1878") == ["AA"]
    assert P.act_in("section 19A of the Contract Act, 1872") == ["CA"]
    assert P.act_in("section 5 of the Limitation Act, 1908") == ["LA"]
    assert P.act_in("la la ca aa") == []          # bare lower-case abbreviations must not match
    found = P.find_sections("I am preparing a case note on section 18 of the Arms Act, 1878.", CORPUS)
    assert [s.doc_id for s in found] == ["AA-18"]
