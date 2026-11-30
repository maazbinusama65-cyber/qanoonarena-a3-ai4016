"""Build DPO preference pairs (A2 Step 3) from the harness DPO seeds.

    python -m harness.build_sft_data --out data_sft.jsonl       # writes data_sft.dpo_seed.jsonl too
    python -m train.build_dpo_pairs                              # writes data_dpo.jsonl

Input : <seeds>  (default data_sft.dpo_seed.jsonl) with prompt / chosen / gold_citations /
        abstain / session_id / turn / type.
Output: data_dpo.jsonl      {"prompt": [chat messages], "chosen": [assistant msg], "rejected": [assistant msg]}
        data_dpo.meta.jsonl one line per pair: negative kind, wrong citations, session, turn
        data_dpo.stats.json counts per negative kind

chosen   = the gold reply JSON, exactly as in the SFT data.
rejected = the SAME JSON shape with a WRONG but plausible citation, so the only signal DPO sees
           is "which document do I cite" (or "should I abstain").  Negative kinds:

  statute_neighbour    gold statute -> a nearby section of the same Act (PPC-379 -> PPC-380 / PPC-411),
                       never one of the gold citations.  Answer text is unchanged.
  statute_same_act     fallback when no neighbour is free: any other section of the same Act.
  judgment_in_context  gold SHC case -> another SHC case that the retriever also put in the prompt
  judgment_random      gold SHC case -> another real SHC case id
  abstain_overconfident  gold says "I am not sure" -> confident answer, abstain=false, one wrong
                       citation (preferring a document that is in the prompt, so it looks plausible)
  false_abstain        (<= --false-abstain-rate of answerable turns) "I am not sure", no citations

Every rejected citation exists in the corpus and is disjoint from the gold citations of that turn.
Everything is driven by a fixed seed (default: seeds[0] from harness/config.yaml), and the random
stream of one pair depends only on (seed, session_id, turn), so the output does not depend on
file order or on the cap.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python train/build_dpo_pairs.py`
    sys.path.insert(0, str(ROOT))

from harness.common import Corpus, load_config, read_jsonl, write_jsonl  # noqa: E402

NEAR_K = 4                 # choose among the K closest free sections of the same Act
IN_CONTEXT_P = 0.5         # chance to use a retrieved-but-wrong SHC case when one exists
DEFAULT_FALSE_ABSTAIN_RATE = 0.10
MAX_FALSE_ABSTAIN_RATE = 0.15
ABSTAIN_TEXT = "I am not sure. The documents provided do not contain this provision."
_ID_IN_PROMPT = re.compile(r"\[([A-Z]{2,5}-[0-9]+[A-Z]*)\]")
_SECTION = re.compile(r"^([A-Z]+)-(\d+)([A-Za-z]*)$")


def base_id(doc_id: str) -> str:
    return doc_id.split("@")[0].strip()


def is_judgment(doc_id: str) -> bool:
    return base_id(doc_id).startswith("SHC-")


def parse_section(doc_id: str):
    """PPC-489F -> ('PPC', 489, 'F'); None for ids that are not Act sections."""
    m = _SECTION.match(base_id(doc_id))
    return (m.group(1), int(m.group(2)), m.group(3).upper()) if m else None


def rng_for(seed: int, session_id: str, turn: int) -> random.Random:
    # string seeds are hashed with SHA-512 by random.Random: stable across runs and platforms
    return random.Random(f"{seed}|{session_id}|{turn}")


class Sampler:
    """Chooses wrong-but-plausible citations; every id it returns exists in the corpus."""

    def __init__(self, corpus: Corpus):
        self.corpus = corpus
        self.by_act: dict[str, list[tuple[int, str, str]]] = {}
        self.judgments: list[str] = []
        for did in sorted(corpus.docs):
            b = base_id(did)
            if is_judgment(b):
                if b not in self.judgments:
                    self.judgments.append(b)
                continue
            p = parse_section(b)
            if p and (p[1], p[2], b) not in self.by_act.get(p[0], []):
                self.by_act.setdefault(p[0], []).append((p[1], p[2], b))
        self.statutes = sorted(b for rows in self.by_act.values() for _, _, b in rows)

    # -- helpers ---------------------------------------------------------------------------
    def in_context_ids(self, prompt: list[dict]) -> list[str]:
        """Ids of documents shown in the prompt (retrieved hits), in order, that exist in the corpus."""
        text = "\n".join(m["content"] for m in prompt if m.get("role") == "user")
        text = text.split("DOCUMENTS:", 1)[-1].split("MEMORY:", 1)[0]
        seen: list[str] = []
        for m in _ID_IN_PROMPT.findall(text):
            if m not in seen and self.corpus.exists(m):
                seen.append(m)
        return seen

    def statute_wrong(self, gold_id: str, banned: set[str], rng: random.Random) -> tuple[str, str] | None:
        p = parse_section(gold_id)
        act = p[0] if p else None
        pool = [r for r in self.by_act.get(act, []) if r[2] not in banned] if act else []
        if p and pool:
            # nearest by section number, then by letter suffix, then id (deterministic order)
            pool.sort(key=lambda r: (abs(r[0] - p[1]), r[1] != p[2], r[0], r[1], r[2]))
            return rng.choice(pool[:NEAR_K])[2], "statute_neighbour"
        if act is None:  # unknown id shape: any statute
            pool2 = [s for s in self.statutes if s not in banned]
            return (rng.choice(pool2), "statute_same_act") if pool2 else None
        return None

    def judgment_wrong(self, banned: set[str], context: list[str], rng: random.Random) -> tuple[str, str] | None:
        ctx = [c for c in context if is_judgment(c) and c not in banned]
        if ctx and rng.random() < IN_CONTEXT_P:
            return rng.choice(ctx), "judgment_in_context"
        pool = [j for j in self.judgments if j not in banned]
        return (rng.choice(pool), "judgment_random") if pool else None

    def any_wrong(self, banned: set[str], context: list[str], rng: random.Random) -> str | None:
        ctx = [c for c in context if c not in banned]
        if ctx:
            return rng.choice(ctx)
        pool = [s for s in self.statutes + self.judgments if s not in banned]
        return rng.choice(pool) if pool else None

    def describe(self, doc_id: str) -> str:
        d = self.corpus.get(doc_id)
        if d is None:
            return doc_id
        if d.kind == "statute":
            return f"Section {d.meta.get('section', '')} of the {d.meta.get('act', '')}".replace("  ", " ").strip()
        return f"the judgment {d.title}".strip()


def reply(answer: str, citations: list[str], abstain: bool) -> list[dict]:
    body = json.dumps({"answer": answer, "citations": citations, "abstain": abstain}, ensure_ascii=False)
    return [{"role": "assistant", "content": body}]


def make_pair(seed_row: dict, sampler: Sampler, seed: int, false_abstain_rate: float) -> dict | None:
    """Return {'pair': ..., 'meta': ...} for one DPO seed, or None if no valid negative exists."""
    rng = rng_for(seed, seed_row["session_id"], seed_row["turn"])
    chosen = seed_row["chosen"]
    gold_obj = json.loads(chosen[0]["content"])
    gold = [base_id(c) for c in seed_row.get("gold_citations") or gold_obj.get("citations") or []]
    banned = set(gold)
    context = sampler.in_context_ids(seed_row["prompt"])
    abstain = bool(seed_row.get("abstain"))
    wrong: list[str] = []

    if abstain:
        w = sampler.any_wrong(banned, context, rng)
        if w is None:
            return None
        wrong, kind = [w], "abstain_overconfident"
        text = f"{sampler.describe(w)} governs this question."
        rejected = reply(text, wrong, False)
    elif rng.random() < false_abstain_rate:
        kind, rejected = "false_abstain", reply(ABSTAIN_TEXT, [], True)
    else:
        kinds = set()
        for g in gold:
            used = banned | set(wrong)
            got = sampler.judgment_wrong(used, context, rng) if is_judgment(g) else sampler.statute_wrong(g, used, rng)
            if got is None:
                return None
            wrong.append(got[0])
            kinds.add(got[1])
        if not wrong:  # non-abstain turn without gold citations: nothing to corrupt
            return None
        kind = kinds.pop() if len(kinds) == 1 else "mixed"
        rejected = reply(gold_obj["answer"], wrong, bool(gold_obj.get("abstain")))

    if rejected[0]["content"] == chosen[0]["content"]:
        return None
    return {
        "pair": {"prompt": seed_row["prompt"], "chosen": chosen, "rejected": rejected},
        "meta": {"session_id": seed_row["session_id"], "turn": seed_row["turn"], "type": seed_row.get("type"),
                 "kind": kind, "gold_citations": gold, "rejected_citations": wrong},
    }


def build_pairs(seed_rows: list[dict], corpus: Corpus, seed: int, cap: int,
                false_abstain_rate: float = DEFAULT_FALSE_ABSTAIN_RATE):
    """Deterministic: returns (pairs, metas, stats)."""
    if not 0 <= false_abstain_rate <= MAX_FALSE_ABSTAIN_RATE:
        raise ValueError(f"false_abstain_rate must be in [0, {MAX_FALSE_ABSTAIN_RATE}]")
    sampler = Sampler(corpus)
    built, skipped = [], 0
    for row in seed_rows:
        res = make_pair(row, sampler, seed, false_abstain_rate)
        if res is None:
            skipped += 1
        else:
            built.append(res)
    total_before_cap = len(built)
    if cap and len(built) > cap:  # seeded subsample, original order kept
        keep = set(random.Random(f"{seed}|cap").sample(range(len(built)), cap))
        built = [b for i, b in enumerate(built) if i in keep]
    pairs = [b["pair"] for b in built]
    metas = [b["meta"] for b in built]
    kinds = Counter(m["kind"] for m in metas)
    stats = {"seed": seed, "input_seeds": len(seed_rows), "skipped_no_valid_negative": skipped,
             "pairs_before_cap": total_before_cap, "cap": cap, "pairs": len(pairs),
             "per_kind": dict(sorted(kinds.items())),
             "per_type": dict(sorted(Counter(str(m["type"]) for m in metas).items())),
             "false_abstain_share": round(kinds.get("false_abstain", 0) / max(1, len(pairs)), 4)}
    return pairs, metas, stats


def main(argv=None):
    cfg = load_config()
    seeds_default = cfg["seeds"][0]
    p = argparse.ArgumentParser(description="Build DPO pairs (chosen = gold, rejected = wrong citation)")
    p.add_argument("--seeds-file", default="data_sft.dpo_seed.jsonl")
    p.add_argument("--out", default="data_dpo.jsonl")
    p.add_argument("--seed", type=int, default=seeds_default)
    p.add_argument("--cap", type=int, default=cfg["training"]["max_train_examples"])
    p.add_argument("--false-abstain-rate", type=float, default=DEFAULT_FALSE_ABSTAIN_RATE,
                   help=f"share of answerable turns whose rejected side is 'I am not sure' (max {MAX_FALSE_ABSTAIN_RATE})")
    a = p.parse_args(argv)

    seed_rows = read_jsonl(a.seeds_file)
    pairs, metas, stats = build_pairs(seed_rows, Corpus(), a.seed, a.cap, a.false_abstain_rate)
    write_jsonl(a.out, pairs)
    stem = a.out[:-6] if a.out.endswith(".jsonl") else a.out
    write_jsonl(stem + ".meta.jsonl", metas)
    Path(stem + ".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"wrote {len(pairs)} pairs to {a.out} (seed {a.seed}, cap {a.cap}, {len(seed_rows)} seeds read)")
    for k, v in stats["per_kind"].items():
        print(f"  {k:24s} {v:5d}  ({100 * v / max(1, len(pairs)):.1f}%)")
    print("  per type:", stats["per_type"], "| skipped:", stats["skipped_no_valid_negative"])


if __name__ == "__main__":
    main()
