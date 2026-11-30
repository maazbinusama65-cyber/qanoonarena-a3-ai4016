"""Runtime citation monitor (Step 4, item 2).

Policy (documented in the report): DROP, don't block.
  - A citation is "grounded" only if its document id was in the documents retrieved this turn
    or in the memory text (`allowed_ids`) AND it exists in the corpus.
  - Ungrounded or non-existent citations are removed from the answer, so a wrong citation can
    never reach the user (error code E5). The removed ids are written to the trace flags.
  - The answer text is never rewritten and abstention is never forced: blocking would raise
    wrong refusals (E7), which the competition also penalises.
  - If every citation had to be dropped from a non-abstaining answer, the flag
    `answer_left_uncited` is set so the trace shows an answer with no support.
"""
from __future__ import annotations

from dataclasses import replace


def _base(doc_id: str) -> str:
    return doc_id.split("@")[0]


def check(answer, allowed_ids: set[str], corpus) -> tuple[object, dict]:
    allowed_base = {_base(a) for a in allowed_ids}
    kept, ungrounded, missing = [], [], []
    for c in answer.citations:
        if not corpus.exists(_base(c)):
            missing.append(c)
        elif c in allowed_ids or _base(c) in allowed_base:
            kept.append(c)
        else:
            ungrounded.append(c)
    dropped = ungrounded + missing
    flags = {
        "ungrounded": dropped,
        "not_in_corpus": missing,
        "n_ungrounded": len(dropped),
        "action": "dropped" if dropped else "none",
        "answer_left_uncited": bool(dropped and not kept and not answer.abstain),
    }
    if dropped:
        answer = replace(answer, citations=kept)
    return answer, flags
