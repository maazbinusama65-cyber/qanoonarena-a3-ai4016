"""Render training-loss graphs from train/logs/*_loss.csv (written by train_sft.py / train_dpo.py).

    python -m train.plot_loss                       # train/logs/sft_loss.csv + dpo_loss.csv -> train/logs/loss.png
    python -m train.plot_loss train/logs/sft_loss.csv --out sft_loss.png
    python -m train.plot_loss --include-tiny        # also plot CPU smoke-test logs

Top row: loss per optimizer step (raw + moving average). DPO runs add a second row with the
implicit-reward margin and preference accuracy when the CSV has them.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent / "logs"


def read_csv(path: Path) -> dict[str, list[float]]:
    cols: dict[str, list[float]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                if v not in ("", None):
                    try:
                        cols.setdefault(k, []).append(float(v))
                    except ValueError:
                        pass
    return cols


def moving_average(xs: list[float], window: int) -> list[float]:
    if window <= 1 or len(xs) < 2:
        return xs
    out, run = [], 0.0
    for i, x in enumerate(xs):
        run += x
        if i >= window:
            run -= xs[i - window]
        out.append(run / min(i + 1, window))
    return out


def plot(csvs: list[Path], out: Path, window: int) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = [(p.name.replace("_loss.csv", ""), read_csv(p)) for p in csvs]
    data = [(n, d) for n, d in data if d.get("loss")]
    if not data:
        raise SystemExit("no loss rows found in the given CSV files")
    has_dpo = any(d.get("rewards/margins") for _, d in data)
    rows = 2 if has_dpo else 1
    fig, axes = plt.subplots(rows, len(data), figsize=(5.6 * len(data), 3.8 * rows), squeeze=False)
    for j, (name, d) in enumerate(data):
        ax = axes[0][j]
        steps = d["step"][: len(d["loss"])]
        ax.plot(steps, d["loss"], color="#9ecae1", lw=1, label="loss")
        ax.plot(steps, moving_average(d["loss"], window), color="#08519c", lw=2, label=f"moving avg ({window})")
        ax.set_title(f"{name}: training loss")
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("loss")
        ax.grid(alpha=0.3)
        ax.legend()
        if has_dpo:
            ax2 = axes[1][j]
            if d.get("rewards/margins"):
                ax2.plot(d["step"][: len(d["rewards/margins"])], moving_average(d["rewards/margins"], window),
                         color="#cb181d", lw=2, label="reward margin")
                ax2.set_ylabel("chosen - rejected reward")
                if d.get("rewards/accuracies"):
                    ax3 = ax2.twinx()
                    ax3.plot(d["step"][: len(d["rewards/accuracies"])], moving_average(d["rewards/accuracies"], window),
                             color="#238b45", lw=1.5, label="accuracy")
                    ax3.set_ylim(0, 1.05)
                    ax3.set_ylabel("preference accuracy")
                ax2.set_xlabel("optimizer step")
                ax2.set_title(f"{name}: DPO reward margin")
                ax2.grid(alpha=0.3)
            else:
                ax2.axis("off")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Plot training loss from train/logs/*_loss.csv")
    p.add_argument("csv", nargs="*", help="loss CSV files (default: sft then dpo logs found in train/logs)")
    p.add_argument("--out", default=str(LOG_DIR / "loss.png"))
    p.add_argument("--window", type=int, default=10, help="moving-average window in steps")
    p.add_argument("--include-tiny", action="store_true", help="also plot tiny_* smoke-test logs")
    a = p.parse_args(argv)
    paths = [Path(c) for c in a.csv]
    if not paths:
        paths = sorted(LOG_DIR.glob("*_loss.csv"), key=lambda q: (not q.name.startswith("sft"), q.name))
        if not a.include_tiny:
            paths = [q for q in paths if not q.name.startswith("tiny_")]
    if not paths:
        raise SystemExit(f"no *_loss.csv files in {LOG_DIR}; run train_sft / train_dpo first")
    print("wrote", plot(paths, Path(a.out), a.window))


if __name__ == "__main__":
    main()
