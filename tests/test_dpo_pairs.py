"""Unit tests for train/build_dpo_pairs.py (no model, no GPU).

Uses the real corpus (harness/corpus) and synthetic DPO seeds, so the tests do not depend on
having run `python -m harness.build_sft_data`.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.common import Corpus  # noqa: E402
from train import build_dpo_pairs as B  # noqa: E402

SEED = 13


@pytest.fixture(scope="module")
def corpus():
    return Corpus()


def _doc_block(doc_ids):
    return "\n\n".join(f"[{d}] some title" for d in doc_ids)


def _seed(corpus, i, gold, abstain=False, context_extra=()):
    reply = {"answer": "I am not sure. The documents provided do not contain this provision." if abstain
             else f"Gold answer {i}.", "citations": list(gold), "abstain": abstain}
    ctx = list(gold) + list(context_extra)
    prompt = [{"role": "system", "content": "sys"},
              {"role": "user", "content": f"DOCUMENTS:\n{_doc_block(ctx)}\n\nMEMORY:\n(empty)\n\nQUESTION:\nq{i}"}]
    return {"prompt": prompt, "chosen": [{"role": "assistant", "content": json.dumps(reply)}],
            "gold_citations": list(gold), "abstain": abstain, "session_id": f"S{i}", "turn": 1, "type": "T1"}


@pytest.fixture(scope="module")
def seeds(corpus):
    rng = random.Random(0)
    statutes = sorted(d for d in corpus.docs if not d.startswith("SHC-"))
    judgments = sorted(d for d in corpus.docs if d.startswith("SHC-"))
    rows = []
    for i in range(300):
        rows.append(_seed(corpus, i, [rng.choice(statutes)]))
    for i in range(300, 450):
        rows.append(_seed(corpus, i, [rng.choice(judgments)], context_extra=rng.sample(judgments, 2)))
    for i in range(450, 550):
        rows.append(_seed(corpus, i, [], abstain=True, context_extra=rng.sample(statutes, 2)))
    for i in range(550, 560):  # a turn with two gold citations
        rows.append(_seed(corpus, i, [rng.choice(statutes), rng.choice(judgments)]))
    return rows


@pytest.fixture(scope="module")
def built(seeds, corpus):
    return B.build_pairs(seeds, corpus, SEED, cap=2000)


def _cits(msgs):
    return json.loads(msgs[0]["content"])["citations"]


def test_rejected_never_equals_chosen(built):
    pairs, _, _ = built
    assert pairs
    assert all(p["rejected"][0]["content"] != p["chosen"][0]["content"] for p in pairs)


def test_pair_schema_is_chat_format(built):
    pairs, _, _ = built
    for p in pairs:
        assert set(p) == {"prompt", "chosen", "rejected"}
        assert p["chosen"][0]["role"] == p["rejected"][0]["role"] == "assistant"
        for side in ("chosen", "rejected"):
            obj = json.loads(p[side][0]["content"])
            assert set(obj) == {"answer", "citations", "abstain"}


def test_rejected_citations_exist_and_are_disjoint_from_gold(built, corpus):
    pairs, metas, _ = built
    for p, m in zip(pairs, metas):
        gold = {B.base_id(c) for c in _cits(p["chosen"])}
        rej = _cits(p["rejected"])
        for c in rej:
            assert corpus.exists(c), f"{c} is not in the corpus"
            assert B.base_id(c) not in gold, f"{c} is a gold citation"
        assert rej == m["rejected_citations"]


def test_statute_negatives_stay_in_same_act_and_near(built, corpus):
    pairs, metas, _ = built
    checked = 0
    for p, m in zip(pairs, metas):
        if m["kind"] != "statute_neighbour" or len(m["gold_citations"]) != 1:
            continue
        g, r = m["gold_citations"][0], m["rejected_citations"][0]
        pg, pr = B.parse_section(g), B.parse_section(r)
        assert pg[0] == pr[0]                       # same Act
        acts = [x for x in corpus.docs if x.startswith(pg[0] + "-")]
        assert len(acts) < 2 or abs(pg[1] - pr[1]) <= 60   # near neighbour, not an arbitrary section
        checked += 1
    assert checked > 100


def test_judgment_negatives_are_other_real_shc_cases(built, corpus):
    pairs, metas, _ = built
    seen = 0
    for m in metas:
        if m["kind"] in ("judgment_in_context", "judgment_random"):
            assert all(c.startswith("SHC-") and corpus.exists(c) for c in m["rejected_citations"])
            assert not set(m["rejected_citations"]) & set(m["gold_citations"])
            seen += 1
    assert seen > 50


def test_abstain_turns_get_confident_wrong_answers(built):
    pairs, metas, _ = built
    n = 0
    for p, m in zip(pairs, metas):
        if m["kind"] != "abstain_overconfident":
            continue
        rej = json.loads(p["rejected"][0]["content"])
        assert rej["abstain"] is False and len(rej["citations"]) == 1
        assert json.loads(p["chosen"][0]["content"])["abstain"] is True
        n += 1
    assert n == 100


def test_false_abstain_share_is_a_minority(built, seeds):
    pairs, metas, stats = built
    assert 0 < stats["false_abstain_share"] <= B.MAX_FALSE_ABSTAIN_RATE + 0.05   # sampling noise
    for p, m in zip(pairs, metas):
        if m["kind"] == "false_abstain":
            rej = json.loads(p["rejected"][0]["content"])
            assert rej["abstain"] is True and rej["citations"] == []
            assert json.loads(p["chosen"][0]["content"])["abstain"] is False


def test_false_abstain_rate_above_limit_is_rejected(seeds, corpus):
    with pytest.raises(ValueError):
        B.build_pairs(seeds[:5], corpus, SEED, 100, false_abstain_rate=0.5)


def test_multi_citation_gold_is_fully_replaced(built):
    pairs, metas, _ = built
    for p, m in zip(pairs, metas):
        if len(m["gold_citations"]) == 2 and m["kind"] != "false_abstain":
            assert len(m["rejected_citations"]) == 2
            assert not set(m["rejected_citations"]) & set(m["gold_citations"])


def test_deterministic_under_same_seed(seeds, corpus):
    a = B.build_pairs(seeds, corpus, SEED, cap=2000)
    b = B.build_pairs(seeds, corpus, SEED, cap=2000)
    assert a == b
    assert json.dumps(a[0], sort_keys=True) == json.dumps(b[0], sort_keys=True)


def test_different_seed_changes_output(seeds, corpus):
    a, _, _ = B.build_pairs(seeds, corpus, SEED, cap=2000)
    b, _, _ = B.build_pairs(seeds, corpus, SEED + 1, cap=2000)
    assert a != b


def test_pair_does_not_depend_on_file_order(seeds, corpus):
    fwd, mf, _ = B.build_pairs(seeds, corpus, SEED, cap=2000)
    rev, mr, _ = B.build_pairs(list(reversed(seeds)), corpus, SEED, cap=2000)
    by_key = {(m["session_id"], m["turn"]): p for p, m in zip(fwd, mf)}
    for p, m in zip(rev, mr):
        assert by_key[(m["session_id"], m["turn"])] == p


def test_cap_is_respected_and_deterministic(seeds, corpus):
    a, ma, sa = B.build_pairs(seeds, corpus, SEED, cap=100)
    b, mb, _ = B.build_pairs(seeds, corpus, SEED, cap=100)
    assert len(a) == 100 and a == b and ma == mb
    assert sa["pairs_before_cap"] > 100


def test_stats_account_for_every_pair(built):
    pairs, _, stats = built
    assert sum(stats["per_kind"].values()) == len(pairs) == stats["pairs"]


def test_real_seed_file_if_present(corpus):
    """If `harness.build_sft_data` has been run, every real pair must satisfy the invariants."""
    fp = ROOT / "data_sft.dpo_seed.jsonl"
    if not fp.exists():
        pytest.skip("data_sft.dpo_seed.jsonl not built")
    from harness.common import read_jsonl
    pairs, metas, _ = B.build_pairs(read_jsonl(fp), corpus, SEED, cap=2000)
    for p, m in zip(pairs, metas):
        gold = set(m["gold_citations"])
        assert p["rejected"] != p["chosen"]
        for c in _cits(p["rejected"]):
            assert corpus.exists(c) and c not in gold
