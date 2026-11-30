"""Step 4 dashboard: compare the four versions on score, tokens, speed and wrong citations.

    python scripts/dashboard.py --group G07 --split dev            # writes report/dashboard.png + .md

Reads results/<group>_<config>_<split>_s<seed>.json (the evaluator's manifests), averages the
3 seeds and draws +/- 1 standard deviation bars. Mock-backend runs are refused unless
--allow-mock (they only prove the pipeline runs and must never be presented as results).
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PANELS = [("score", "Composite score (0-100)"), ("tokens_per_turn", "Tokens per turn"),
          ("latency_p50_ms", "Median latency (ms)"), ("ungrounded_rate", "Wrong (ungrounded) citation rate")]
ORDER = ["M0+A0", "M3+A0", "M0+A2", "M3+A2"]


def load(group: str, split: str, results_dir: Path, allow_mock: bool):
    runs = defaultdict(list)
    for fp in sorted(results_dir.glob(f"{group}_*_{split}_s*.json")):
        m = json.loads(fp.read_text(encoding="utf-8"))
        if m.get("backend") == "mock" and not allow_mock:
            print(f"skipping mock run {fp.name}", file=sys.stderr)
            continue
        runs[m["config"]].append(m)
    return runs


def ordered(runs) -> list[str]:
    return [c for c in ORDER if c in runs] + [c for c in runs if c not in ORDER]


def table(runs) -> str:
    lines = ["| version | seeds | " + " | ".join(label for _, label in PANELS) + " |",
             "|---|---|" + "---|" * len(PANELS)]
    for cfg in ordered(runs):
        cells = []
        for key, _ in PANELS:
            vals = [r["summary"].get(key, 0) for r in runs[cfg]]
            cells.append(f"{st.mean(vals):.3g} ± {st.pstdev(vals):.2g}")
        lines.append(f"| {cfg} | {len(runs[cfg])} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--out", default=str(ROOT / "report" / "dashboard"))
    p.add_argument("--allow-mock", action="store_true")
    a = p.parse_args(argv)
    runs = load(a.group, a.split, Path(a.results_dir), a.allow_mock)
    if not runs:
        raise SystemExit("No (non-mock) results found. Run harness.evaluate with the hf backend first.")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    md = table(runs)
    out.with_suffix(".md").write_text(md + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfgs = ordered(runs)
    fig, axes = plt.subplots(1, len(PANELS), figsize=(4 * len(PANELS), 3.6))
    for ax, (key, label) in zip(axes, PANELS):
        vals = [[r["summary"].get(key, 0) for r in runs[c]] for c in cfgs]
        ax.bar(range(len(cfgs)), [st.mean(v) for v in vals], yerr=[st.pstdev(v) for v in vals], capsize=4,
               color=["#7a7a7a"] + ["#2b6cb0"] * (len(cfgs) - 1))
        ax.set_xticks(range(len(cfgs)), cfgs, rotation=25)
        ax.set_title(label, fontsize=10)
    fig.suptitle(f"QanoonArena {a.group} - {a.split} (mean of seeds, bars = 1 s.d.)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=160)
    print(md)
    print(f"wrote {out.with_suffix('.png')} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
