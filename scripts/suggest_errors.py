"""Step 4 helper: propose E1-E8 labels for failed turns, to be CHECKED BY A HUMAN.

    python scripts/suggest_errors.py --group G07 --split dev --n 60 > ERRORS_draft.csv

The assignment wants 60 labelled mistakes. This script only pre-fills the table from the
results columns (rules below) and spreads the sample over the four versions. Open each
trace/answer and correct the label before submitting it as ERRORS.csv. It ignores mock runs.

  E8 parse_ok = 0                       E6 answered but should abstain
  E7 abstained but should answer        E5 ungrounded or unsupported citation
  E3 memory-dependent T3 turn wrong     E2 T4 (amendment) turn wrong
  E1 none of the gold citations found   (E4, a wrong fact read from memory, needs the memory_read span)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def num(row, key, default=0.0):
    v = row.get(key, "")
    return float(v) if v not in ("", None) else default


def suggest(row) -> tuple[str, str] | None:
    if num(row, "parse_ok", 1) == 0:
        return "E8", ""
    expected, got = num(row, "abstain_expected"), num(row, "abstained")
    if expected and not got:
        return "E6", ""
    if not expected and got:
        return "E7", ""
    if expected:
        return None
    bad_cite = num(row, "ungrounded_cites") > 0 or (row.get("cite_precision") != "" and num(row, "cite_precision", 1) < 1)
    if num(row, "correct", 1) == 1 and not bad_cite:
        return None
    sec = "E5" if bad_cite else ""
    if row["family"] == "T3" and num(row, "memory_recall", 1) == 0:
        return "E3", sec
    if row["family"] == "T4" and num(row, "correct", 1) == 0:
        return "E2", sec
    if row.get("cite_recall") != "" and num(row, "cite_recall", 1) == 0:
        return "E1", sec
    return (sec, "") if sec else None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args(argv)
    pool = []
    for fp in sorted((ROOT / "results").glob(f"{a.group}_*_{a.split}_s*.csv")):
        manifest = json.loads(fp.with_suffix(".json").read_text(encoding="utf-8"))
        if manifest.get("backend") == "mock":
            continue
        with open(fp, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                s = suggest(row)
                if s:
                    pool.append({"config": row["config"], "seed": row["seed"], "session_id": row["session_id"],
                                 "turn": row["turn"], "code": s[0], "secondary_code": s[1],
                                 "note": "AUTO-SUGGESTED - verify against the trace and fix"})
    if not pool:
        raise SystemExit("No failed turns from non-mock runs found.")
    random.Random(a.seed).shuffle(pool)
    by_cfg: dict[str, list] = {}
    for r in pool:
        by_cfg.setdefault(r["config"], []).append(r)
    picked: list[dict] = []
    while len(picked) < a.n and any(by_cfg.values()):          # round-robin over the versions
        for cfg in sorted(by_cfg):
            if by_cfg[cfg] and len(picked) < a.n:
                picked.append(by_cfg[cfg].pop())
    w = csv.DictWriter(sys.stdout, fieldnames=["config", "seed", "session_id", "turn", "code", "secondary_code", "note"])
    w.writeheader()
    w.writerows(picked)
    print(f"# {len(picked)} rows (pool {len(pool)})", file=sys.stderr)


if __name__ == "__main__":
    main()
