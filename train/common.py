"""Shared helpers for train_sft.py / train_dpo.py (QanoonArena A2: QLoRA SFT, then DPO).

Everything heavy (torch, transformers, trl, peft) is imported lazily inside functions so that
`--help`, `--dry-run` and the data builder work on a machine without a GPU stack.
"""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import platform
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python train/train_sft.py`
    sys.path.insert(0, str(ROOT))

from harness.common import load_config, read_jsonl  # noqa: E402

LOG_DIR = Path(__file__).resolve().parent / "logs"
TINY_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"       # cached locally; CPU smoke tests only
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GRAD_ACCUM = 8             # per-device batch 1 x 8 accumulation = effective batch 8 (fits 6 GB / T4)
WARMUP_FRACTION = 0.03
LOSS_COLUMNS = ["step", "epoch", "loss", "learning_rate", "grad_norm", "rewards/chosen",
                "rewards/rejected", "rewards/accuracies", "rewards/margins", "logps/chosen",
                "logps/rejected", "eval_loss"]


# ----------------------------------------------------------------------------------- config
@dataclass
class Plan:
    """Everything a run needs, resolved from config.yaml plus (smoke-only) overrides."""
    kind: str                  # "sft" or "dpo"
    run_name: str
    model_name: str
    tiny: bool
    seed: int
    epochs: float
    learning_rate: float
    max_seq_len: int
    max_examples: int
    max_steps: int
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    dpo_beta: float | None
    adapter_in: str | None
    adapter_out: str
    overrides: list[str]


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data", help="input JSONL (default: data_sft.jsonl for SFT, data_dpo.jsonl for DPO)")
    p.add_argument("--dry-run", action="store_true",
                   help="resolve config, load + length-check the data, print the plan, and exit (no model is loaded)")
    p.add_argument("--max-steps", type=int, default=-1, help="stop after N optimizer steps (smoke / timing runs)")
    p.add_argument("--tiny-model", action="store_true",
                   help=f"use {TINY_MODEL} (cached) without 4-bit for a CPU smoke test; outputs get a 'tiny' prefix")
    p.add_argument("--seed", type=int, help="default: seeds[0] from harness/config.yaml")
    p.add_argument("--adapter-out", help="where to save the adapter")
    p.add_argument("--run-name", help="log file stem under train/logs/")
    p.add_argument("--overlength", choices=["drop", "keep"], default="drop",
                   help="examples longer than max_seq_len would lose their answer to truncation: drop them (default) or keep")
    p.add_argument("--max-examples", type=int, help="SMOKE ONLY: use fewer examples than the config allows")
    p.add_argument("--max-seq-len", type=int, help="SMOKE ONLY: override config max_seq_len")


def resolve_plan(kind: str, a: argparse.Namespace, cfg: dict) -> Plan:
    T = cfg["training"]
    tiny = bool(a.tiny_model)
    prefix = "tiny_" if tiny else ""
    overrides = []
    seed = a.seed if a.seed is not None else cfg["seeds"][0]
    if a.seed is not None and a.seed != cfg["seeds"][0]:
        overrides.append(f"seed={a.seed}")
    max_len = a.max_seq_len or T["max_seq_len"]
    if a.max_seq_len:
        overrides.append(f"max_seq_len={a.max_seq_len}")
    max_ex = min(a.max_examples or T["max_train_examples"], T["max_train_examples"])
    if a.max_examples:
        overrides.append(f"max_examples={a.max_examples}")
    if a.max_steps > 0:
        overrides.append(f"max_steps={a.max_steps}")
    if kind == "sft":
        lr, epochs, beta = T["learning_rate"], T["epochs"], None
        default_out, adapter_in = f"adapters/{prefix}a1_sft", None
    else:
        lr, epochs, beta = T["dpo_learning_rate"], 1, T["dpo_beta"]   # config has no DPO epoch count: 1 pass
        default_out, adapter_in = f"adapters/{prefix}a2", f"adapters/{prefix}a1_sft"
    return Plan(kind=kind, run_name=a.run_name or f"{prefix}{kind}", model_name=TINY_MODEL if tiny else cfg["model"]["base_model"],
                tiny=tiny, seed=seed, epochs=epochs, learning_rate=lr, max_seq_len=max_len,
                max_examples=max_ex, max_steps=a.max_steps, lora_r=T["lora_r"], lora_alpha=T["lora_alpha"],
                lora_dropout=T["lora_dropout"], dpo_beta=beta, adapter_in=adapter_in,
                adapter_out=a.adapter_out or default_out,
                overrides=overrides if not tiny else overrides + ["tiny-model"])


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ----------------------------------------------------------------------------------- data
def load_tokenizer(name: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def try_tokenizer(name: str):
    """Tokenizer if available (cache / network), else None so dry-runs still work offline."""
    try:
        return load_tokenizer(name)
    except Exception as e:  # noqa: BLE001 - any failure just means "estimate instead"
        print(f"[warn] tokenizer {name!r} unavailable ({type(e).__name__}); lengths are estimated at 4 chars/token")
        return None


def _len_chat(tok, messages: list[dict]) -> int:
    if tok is None:
        return sum(len(m["content"]) for m in messages) // 4 + 4 * len(messages)
    text = tok.apply_chat_template(messages, tokenize=False)
    return len(tok(text, add_special_tokens=False)["input_ids"])


def sft_rows(path: str) -> list[dict]:
    """{'prompt': [msgs], 'completion': [assistant msg]}: loss is computed on the answer only."""
    out = []
    for r in read_jsonl(path):
        m = r["messages"]
        if len(m) < 2 or m[-1]["role"] != "assistant":
            raise ValueError(f"{path}: every example must end with an assistant message")
        out.append({"prompt": m[:-1], "completion": [m[-1]]})
    return out


def dpo_rows(path: str) -> list[dict]:
    out = []
    for r in read_jsonl(path):
        if not {"prompt", "chosen", "rejected"} <= set(r):
            raise ValueError(f"{path}: every pair needs prompt, chosen and rejected")
        out.append({"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]})
    return out


def row_length(tok, row: dict) -> int:
    """Token length of the longest full sequence this row will produce."""
    if "completion" in row:
        return _len_chat(tok, row["prompt"] + row["completion"])
    # the prompt is shared: tokenize it once with the chosen reply, then adjust by the reply-length difference
    n_chosen = _len_chat(tok, row["prompt"] + row["chosen"])
    reply_delta = _len_chat(tok, row["rejected"]) - _len_chat(tok, row["chosen"])
    return n_chosen + max(0, reply_delta)


def prepare_rows(rows: list[dict], plan: Plan, tok, overlength: str = "drop") -> tuple[list[dict], dict]:
    """Seeded shuffle, cap at max_examples, and (by default) drop examples longer than max_seq_len.

    Truncation would cut the END of a sequence, i.e. the answer we are training on, so such
    examples are dropped instead (the count is reported and stored in the run meta)."""
    rows = list(rows)
    random.Random(plan.seed).shuffle(rows)
    rows = rows[: plan.max_examples]
    lengths = [row_length(tok, r) for r in rows]
    too_long = sum(1 for n in lengths if n > plan.max_seq_len)
    kept = [r for r, n in zip(rows, lengths) if n <= plan.max_seq_len] if overlength == "drop" else rows
    stats = {"examples_loaded": len(rows), "over_max_seq_len": too_long, "overlength_mode": overlength,
             "examples_used": len(kept), "token_len_mean": round(sum(lengths) / max(1, len(lengths)), 1),
             "token_len_max": max(lengths, default=0), "tokenizer": "exact" if tok is not None else "estimated"}
    return kept, stats


def steps_for(n_examples: int, epochs: float, max_steps: int) -> int:
    total = math.ceil(n_examples / GRAD_ACCUM * epochs)
    return min(total, max_steps) if max_steps > 0 else total


def print_plan(plan: Plan, stats: dict, n_steps: int) -> None:
    print("=" * 72)
    print(f"{plan.kind.upper()} plan: model={plan.model_name}  seed={plan.seed}")
    print(f"  examples used {stats['examples_used']} / loaded {stats['examples_loaded']} "
          f"({stats['over_max_seq_len']} longer than max_seq_len={plan.max_seq_len}; tokenizer {stats['tokenizer']})")
    print(f"  token length mean {stats['token_len_mean']}  max {stats['token_len_max']}")
    print(f"  epochs={plan.epochs}  lr={plan.learning_rate}  LoRA r={plan.lora_r} alpha={plan.lora_alpha} "
          f"dropout={plan.lora_dropout}" + (f"  beta={plan.dpo_beta}" if plan.dpo_beta else ""))
    print(f"  per-device batch 1 x grad-accum {GRAD_ACCUM} = effective batch {GRAD_ACCUM}; optimizer steps ~ {n_steps}")
    print(f"  adapter in: {plan.adapter_in or '-'}   adapter out: {plan.adapter_out}")
    print(f"  logs: train/logs/{plan.run_name}_loss.csv and train/logs/{plan.run_name}_meta.json")
    if plan.overrides:
        print(f"  NON-CONFIG settings in this run: {plan.overrides}  (do not use these for submitted adapters)")
    print("=" * 72)


# ----------------------------------------------------------------------------------- hardware / model
def hw_mode(plan: Plan) -> dict:
    import torch
    cuda = torch.cuda.is_available()
    use_4bit = cuda and not plan.tiny
    return {"cuda": cuda, "use_4bit": use_4bit, "fp16": cuda, "gpu": torch.cuda.get_device_name(0) if cuda else None}


def load_base(plan: Plan, mode: dict):
    """Base model: nf4 4-bit + fp16 compute on a GPU (QLoRA); plain fp32 on CPU for the tiny smoke test."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kw: dict = {}
    if mode["use_4bit"]:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True)
        kw["device_map"] = {"": 0}
        kw["dtype"] = torch.float16
    elif mode["cuda"]:
        kw["dtype"] = torch.float16
        kw["device_map"] = {"": 0}
    else:
        kw["dtype"] = torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(plan.model_name, **kw)
    except TypeError:          # transformers < 4.56 calls it torch_dtype
        kw["torch_dtype"] = kw.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(plan.model_name, **kw)
    model.config.use_cache = False
    return model


def enable_checkpointing(model) -> None:
    """Gradient checkpointing + input grads (what prepare_model_for_kbit_training does) without
    up-casting the embeddings to fp32, which would cost ~0.8 GB extra on a 4B model."""
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()


def lora_config(plan: Plan):
    from peft import LoraConfig
    return LoraConfig(r=plan.lora_r, lora_alpha=plan.lora_alpha, lora_dropout=plan.lora_dropout,
                      target_modules=LORA_TARGETS, task_type="CAUSAL_LM")


def force_fp32_trainables(model) -> int:
    """fp16 AMP needs fp32 master weights for the adapter (some TRL versions cast QLoRA adapters to bf16)."""
    import torch
    n = 0
    for prm in model.parameters():
        if prm.requires_grad and prm.dtype != torch.float32:
            prm.data = prm.data.float()
            n += 1
    return n


def save_adapter(model, tok, path: str, adapter_name: str = "default") -> None:
    Path(path).mkdir(parents=True, exist_ok=True)
    try:
        model.save_pretrained(path, selected_adapters=[adapter_name])   # skip the frozen "ref" copy used by DPO
    except TypeError:
        model.save_pretrained(path)
    tok.save_pretrained(path)


# ----------------------------------------------------------------------------------- TRL drift guards
def make_args(cls, **kw):
    """Pass only the settings this TRL / transformers version knows (names change between versions)."""
    names = set(getattr(cls, "__dataclass_fields__", {})) or set(inspect.signature(cls).parameters)
    if "max_length" not in names and "max_seq_length" in names and "max_length" in kw:
        kw["max_seq_length"] = kw.pop("max_length")
    dropped = sorted(k for k in kw if k not in names)
    if dropped:
        print(f"[note] this TRL version has no {dropped}; skipped")
    return cls(**{k: v for k, v in kw.items() if k in names})


def make_trainer(cls, **kw):
    params = inspect.signature(cls.__init__).parameters
    if "processing_class" not in params and "processing_class" in kw:
        kw["tokenizer"] = kw.pop("processing_class")
    return cls(**kw)


def common_train_args(plan: Plan, mode: dict, n_steps: int, output_dir: str) -> dict:
    return dict(
        output_dir=output_dir, num_train_epochs=plan.epochs, max_steps=plan.max_steps if plan.max_steps > 0 else -1,
        learning_rate=plan.learning_rate, lr_scheduler_type="cosine", warmup_steps=int(WARMUP_FRACTION * n_steps),
        per_device_train_batch_size=1, gradient_accumulation_steps=GRAD_ACCUM,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=mode["fp16"], bf16=False, optim="adamw_torch", logging_steps=1, save_strategy="no",
        max_length=plan.max_seq_len, seed=plan.seed, data_seed=plan.seed, report_to="none",
        dataloader_num_workers=0, dataset_num_proc=1, use_cpu=not mode["cuda"], remove_unused_columns=False)


# ----------------------------------------------------------------------------------- logging
def _tc():
    from transformers import TrainerCallback
    return TrainerCallback


def make_loss_callback(path: Path):
    """TrainerCallback that appends one CSV row per logged optimizer step."""
    base = _tc()

    class LossCsv(base):
        def __init__(self):
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(LOSS_COLUMNS)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or ("loss" not in logs and "eval_loss" not in logs):
                return
            row = {"step": state.global_step, "epoch": round(float(state.epoch or 0.0), 4), **logs}
            with open(path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([row.get(c, "") for c in LOSS_COLUMNS])

    return LossCsv()


class RunMeter:
    """Wall-clock time and peak GPU memory around trainer.train()."""

    def __init__(self):
        self.t0 = self.t1 = 0.0
        self.torch = None

    def __enter__(self):
        import torch
        self.torch = torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.t1 = time.time()
        return False

    def result(self) -> dict:
        t = self.torch
        cuda = t.cuda.is_available()
        return {"gpu": t.cuda.get_device_name(0) if cuda else "cpu",
                "gpu_total_gb": round(t.cuda.get_device_properties(0).total_memory / 2**30, 2) if cuda else None,
                "train_seconds": round(self.t1 - self.t0, 1), "train_minutes": round((self.t1 - self.t0) / 60, 2),
                "peak_gpu_allocated_gb": round(t.cuda.max_memory_allocated() / 2**30, 3) if cuda else None,
                "peak_gpu_reserved_gb": round(t.cuda.max_memory_reserved() / 2**30, 3) if cuda else None}


def write_meta(plan: Plan, stats: dict, meter: RunMeter, trainer, extra: dict | None = None) -> Path:
    import peft
    import torch
    import transformers
    try:
        import trl
        trl_v = trl.__version__
    except ImportError:
        trl_v = None
    hist = [h for h in trainer.state.log_history if "loss" in h]
    meta = {"run": plan.run_name, "kind": plan.kind, "model": plan.model_name, "seed": plan.seed,
            "epochs": plan.epochs, "learning_rate": plan.learning_rate, "lora_r": plan.lora_r,
            "lora_alpha": plan.lora_alpha, "lora_dropout": plan.lora_dropout, "dpo_beta": plan.dpo_beta,
            "max_seq_len": plan.max_seq_len, "per_device_batch": 1, "grad_accum": GRAD_ACCUM,
            "effective_batch": GRAD_ACCUM, "max_steps_override": plan.max_steps, "config_overrides": plan.overrides,
            "adapter_in": plan.adapter_in, "adapter_out": plan.adapter_out, **stats,
            "optimizer_steps": trainer.state.global_step,
            "seconds_per_step": round((meter.t1 - meter.t0) / max(1, trainer.state.global_step), 2),
            "first_loss": hist[0]["loss"] if hist else None, "final_loss": hist[-1]["loss"] if hist else None,
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "transformers": transformers.__version__, "trl": trl_v, "peft": peft.__version__},
            **meter.result(), **(extra or {})}
    path = LOG_DIR / f"{plan.run_name}_meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path
