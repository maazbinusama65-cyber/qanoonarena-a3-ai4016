"""DPO on top of the SFT adapter (A2 stage 2): correct citation (chosen) vs wrong citation (rejected).

    python -m train.build_dpo_pairs
    python -m train.train_dpo                      # real run: adapters/a1_sft -> adapters/a2
    python -m train.train_dpo --dry-run
    python -m train.train_dpo --tiny-model --max-steps 2 --max-seq-len 2048 --max-examples 16   # CPU smoke test

Policy   = 4-bit base + the SFT adapter loaded as trainable (continues from SFT).
Reference= TRL's PEFT reference: with TRL >= 1.x and peft >= 0.20 a frozen copy of the SFT
           adapter ("ref"); older versions switch the adapter off, i.e. the plain base model.
           The meta JSON records which one was used ("reference_policy").
Hyperparameters: dpo_beta, dpo_learning_rate, lora_* (inherited from the SFT adapter),
max_seq_len, max_train_examples from harness/config.yaml; 1 epoch (the config has no DPO epoch count).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train import common as C  # noqa: E402


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="DPO on data_dpo.jsonl, continuing from the SFT adapter")
    C.add_common_args(p)
    p.add_argument("--sft-adapter", help="SFT adapter to continue from (default adapters/a1_sft)")
    p.add_argument("--ckpt-dir", help="write resumable checkpoints here (e.g. a Google Drive folder); resumes if one exists")
    p.add_argument("--save-steps", type=int, default=20, help="checkpoint every N optimizer steps (with --ckpt-dir)")
    a = p.parse_args(argv)
    cfg = C.load_config()
    plan = C.resolve_plan("dpo", a, cfg)
    if a.sft_adapter:
        plan.adapter_in = a.sft_adapter

    data_path = a.data or "data_dpo.jsonl"
    tok = C.try_tokenizer(plan.model_name) if a.dry_run else C.load_tokenizer(plan.model_name)
    rows, stats = C.prepare_rows(C.dpo_rows(data_path), plan, tok, a.overlength)
    n_steps = C.steps_for(len(rows), plan.epochs, plan.max_steps)
    C.print_plan(plan, stats, n_steps)
    if a.dry_run:
        print("dry run: nothing loaded, nothing trained")
        return
    if not rows:
        sys.exit("no training pairs left after filtering")
    if not (Path(plan.adapter_in) / "adapter_config.json").exists():
        sys.exit(f"SFT adapter not found at {plan.adapter_in}: run `python -m train.train_sft` first")

    from datasets import Dataset
    from peft import PeftModel
    from trl import DPOConfig, DPOTrainer

    C.set_seed(plan.seed)
    mode = C.hw_mode(plan)
    print(f"hardware: {mode}")
    if not mode["cuda"] and not plan.tiny:
        sys.exit("No CUDA GPU found. Use a GPU (Colab T4 / local), or --tiny-model for a CPU smoke test.")

    base = C.load_base(plan, mode)
    C.enable_checkpointing(base)
    model = PeftModel.from_pretrained(base, plan.adapter_in, is_trainable=True)   # continue from SFT
    model.print_trainable_parameters()

    # Memory: TRL 0.29 computes the reference log-probs inside every training step, on top of the policy
    # forward (2 sequences x ~1.5k tokens x 152k-word vocab logits), which OOMs a 16 GB T4. With
    # precompute_ref_log_probs the frozen reference (SFT-adapter copy) is run once up front, one pair at a
    # time, and its log-probs are stored: the loss is mathematically the same, the step needs far less memory.
    # (use_logits_to_keep does not exist in TRL 0.29.1 DPOConfig, so it is not used.)
    extra = dict(beta=plan.dpo_beta, max_prompt_length=plan.max_seq_len, precompute_ref_log_probs=True,
                 precompute_ref_batch_size=1)
    targs = C.common_train_args(plan, mode, n_steps, a.ckpt_dir or f"outputs/{plan.run_name}")
    if a.ckpt_dir:   # a quota cut-off or disconnect must not lose hours of DPO
        targs.update(save_strategy="steps", save_steps=a.save_steps, save_total_limit=2)
    args = C.make_args(DPOConfig, **targs, **extra)
    # ref_model=None: TRL derives the reference from the PEFT model (see module docstring).
    trainer = C.make_trainer(DPOTrainer, model=model, ref_model=None, args=args, train_dataset=Dataset.from_list(rows),
                             processing_class=tok, callbacks=[C.make_loss_callback(C.LOG_DIR / f"{plan.run_name}_loss.csv")])
    if mode["fp16"]:
        print(f"fp32 master weights for {C.force_fp32_trainables(trainer.model)} adapter tensors")
    has_ref = "ref" in getattr(trainer.model, "peft_config", {})
    reference = "frozen_copy_of_sft_adapter" if has_ref else "base_model_adapter_disabled"
    print(f"reference policy: {reference}")

    ckpts = sorted(Path(a.ckpt_dir).glob("checkpoint-*"), key=lambda q: int(q.name.split("-")[1])) if a.ckpt_dir else []
    resume = str(ckpts[-1]) if ckpts else None
    print(f"resuming from {resume}" if resume else "starting DPO from step 0")
    with C.RunMeter() as meter:
        trainer.train(resume_from_checkpoint=resume)
    C.save_adapter(trainer.model, tok, plan.adapter_out)
    meta = C.write_meta(plan, stats, meter, trainer, {"data": data_path, "reference_policy": reference, "resumed_from": resume})
    print(f"DPO done in {meter.result()['train_minutes']} min -> {plan.adapter_out}; meta {meta}")


if __name__ == "__main__":
    main()
