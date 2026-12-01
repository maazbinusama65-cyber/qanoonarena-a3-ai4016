"""Resumable Colab pipeline: data -> SFT -> DPO -> dev (4 versions, 1 seed) -> secret test (4 versions, 1 seed).

    python scripts/colab_pipeline.py --group G029 --drive /content/drive/MyDrive/qa_out \
        --secret /content/secret_test_questions.jsonl

Every step is skipped if its output already exists, and outputs are copied to --drive after each
step, so after a Colab disconnect you re-run the same command and it continues. Use --trial first
(5 SFT steps, prints seconds per step, deletes its own output). --dry-run only prints the plan.
Seed 13 only: log this as a deviation (3 seeds were not run) in DEVIATIONS.md and the report.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 13
VERSIONS = [("M0", "A0"), ("M3", "A0"), ("M0", "A2"), ("M3", "A2")]   # baseline first: efficiency is measured against it
ADAPTERS = {"A1": "adapters/a1_sft", "A2": "adapters/a2"}
START = time.time()
BUDGET = {"hours": None, "last": 0.0}   # --max-hours guard: stop before a run that would not finish in time
SYNC = ["adapters", "results", "traces", "train/logs", "report/dashboard.png", "report/dashboard.md", "submission", "ERRORS_draft.csv"]


def sh(cmd: list[str], dry: bool) -> None:
    print("\n$", " ".join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, cwd=ROOT, check=True,
                       env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})


def py(*args: str) -> list[str]:
    return [sys.executable, *args]


def copy(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    elif src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def sync(drive: Path, direction: str, dry: bool) -> None:
    for name in SYNC:
        a, b = (ROOT / name, drive / name) if direction == "up" else (drive / name, ROOT / name)
        if not dry and a.exists():
            copy(a, b)
    print(f"[sync {direction}] {drive}", flush=True)


def trial(dry: bool) -> None:
    sh(py("-m", "harness.build_sft_data", "--out", "data_sft.jsonl"), dry) if not (ROOT / "data_sft.jsonl").exists() else None
    sh(py("-m", "train.build_dpo_pairs"), dry) if not (ROOT / "data_dpo.jsonl").exists() else None
    sh(py("-m", "train.train_sft", "--max-steps", "5", "--run-name", "trial_sft", "--adapter-out", "adapters/trial_sft"), dry)
    if dry:
        return
    meta = ROOT / "train/logs/trial_sft_meta.json"
    print("\n--- trial result ---\n", meta.read_text(encoding="utf-8") if meta.exists() else "no meta file written")
    print("SFT total ~ 409 steps x seconds_per_step; DPO ~ 205 steps x (about 1.5-2x that).")
    shutil.rmtree(ROOT / "adapters/trial_sft", ignore_errors=True)
    for f in (ROOT / "train/logs").glob("trial_sft_*"):
        f.unlink()


def run_eval(group: str, mem: str, ad: str, split: str, secret: str | None, dry: bool) -> None:
    cfg = f"{mem}+{ad}"
    done = ROOT / "results" / f"{group}_{cfg}_{'test' if secret else split}_s{SEED}.json"
    if done.exists():
        print(f"skip {done.name} (exists)")
        return
    if BUDGET["hours"] is not None:
        elapsed = (time.time() - START) / 3600
        if elapsed + BUDGET["last"] * 1.15 > BUDGET["hours"]:
            print(f"\nTIME GUARD: {elapsed:.1f} h used, last run took {BUDGET['last']:.1f} h, budget {BUDGET['hours']} h. "
                  f"Stopping before {done.name}; finished runs are saved. Run the same command in a new session to continue.")
            raise SystemExit(0)
    t0 = time.time()
    cmd = ["-m", "harness.evaluate", "--group", group, "--memory", mem, "--adapter", ad,
           "--seed", str(SEED), "--backend", "hf", "--quiet"]
    cmd += ["--split", "test", "--questions", secret] if secret else ["--split", split]
    if ad in ADAPTERS:
        cmd += ["--adapter-path", ADAPTERS[ad]]
    sh(py(*cmd), dry)
    BUDGET["last"] = (time.time() - t0) / 3600


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--drive", required=True, help="folder on Google Drive used for checkpoints")
    ap.add_argument("--secret", help="path to secret_test_questions.jsonl (skip the secret test if omitted)")
    ap.add_argument("--train-type", choices=["A1", "A2"], default="A2",
                    help="A1 = SFT-only (skips DPO; versions M0/M3 x A0/A1) when GPU hours run out")
    ap.add_argument("--max-hours", type=float, help="stop cleanly before a run that would pass this many hours (Kaggle: 11)")
    ap.add_argument("--trial", action="store_true", help="time 5 SFT steps, then stop")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    drive, dry = Path(a.drive), a.dry_run
    BUDGET["hours"] = a.max_hours
    drive.mkdir(parents=True, exist_ok=True)

    if a.trial:
        trial(dry)
        return
    sync(drive, "down", dry)                                                    # resume after a disconnect

    if not (ROOT / "data_sft.jsonl").exists():
        sh(py("-m", "harness.build_sft_data", "--out", "data_sft.jsonl"), dry)
        sh(py("-m", "harness.leakage_check", "data_sft.jsonl", "data_sft.dpo_seed.jsonl"), dry)
    if not (ROOT / "data_dpo.jsonl").exists():
        sh(py("-m", "train.build_dpo_pairs"), dry)
        sh(py("-m", "harness.leakage_check", "data_dpo.jsonl"), dry)

    if not (ROOT / "adapters/a1_sft/adapter_config.json").exists():
        sh(py("-m", "train.train_sft"), dry)
        sync(drive, "up", dry)
    versions = VERSIONS if a.train_type == "A2" else [(m, "A1" if t == "A2" else t) for m, t in VERSIONS]
    if a.train_type == "A2" and not (ROOT / ADAPTERS["A2"] / "adapter_config.json").exists():
        sh(py("-m", "train.train_dpo", "--ckpt-dir", str(drive / "dpo_ckpt")), dry)
        sh(py("-m", "train.plot_loss"), dry)
        sync(drive, "up", dry)

    for mem, ad in versions:                                                    # dev, seed 13
        run_eval(a.group, mem, ad, "dev", None, dry)
        sync(drive, "up", dry)
    sh(py("scripts/dashboard.py", "--group", a.group, "--split", "dev"), dry)
    if not dry:
        with open(ROOT / "ERRORS_draft.csv", "w", encoding="utf-8") as fh:
            print("\n$ scripts/suggest_errors.py ->", fh.name)
            subprocess.run(py("scripts/suggest_errors.py", "--group", a.group, "--split", "dev"),
                           cwd=ROOT, check=True, stdout=fh)
    sync(drive, "up", dry)

    if a.secret:                                                                # secret test, seed 13
        for mem, ad in versions:
            run_eval(a.group, mem, ad, "test", a.secret, dry)
            sync(drive, "up", dry)
        sh(py("-m", "harness.trace_export", "--group", a.group, "--split", "test"), dry)
        sync(drive, "up", dry)
    print("\nALL DONE. Everything is also in", drive)


if __name__ == "__main__":
    main()
