"""QLoRA supervised fine-tuning (A1, and stage 1 of A2).

    python -m harness.build_sft_data --out data_sft.jsonl
    python -m train.train_sft                      # real run -> adapters/a1_sft
    python -m train.train_sft --dry-run            # plan only, no model
    python -m train.train_sft --tiny-model --max-steps 2 --max-seq-len 2048 --max-examples 16   # CPU smoke test

All hyperparameters come from the `training:` block of harness/config.yaml:
epochs, lora_r, lora_alpha, lora_dropout, learning_rate, max_seq_len, max_train_examples.
Batch size is 1 per device with 8 gradient-accumulation steps (effective 8), gradient
checkpointing on, 4-bit nf4 base + fp16 compute: this is what fits a 6 GB laptop GPU or a Colab T4.
The loss is computed on the assistant reply only (prompt/completion format).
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
    p = argparse.ArgumentParser(description="QLoRA SFT on data_sft.jsonl (hyperparameters from harness/config.yaml)")
    C.add_common_args(p)
    a = p.parse_args(argv)
    cfg = C.load_config()
    plan = C.resolve_plan("sft", a, cfg)

    data_path = a.data or "data_sft.jsonl"
    tok = C.try_tokenizer(plan.model_name) if a.dry_run else C.load_tokenizer(plan.model_name)
    rows, stats = C.prepare_rows(C.sft_rows(data_path), plan, tok, a.overlength)
    n_steps = C.steps_for(len(rows), plan.epochs, plan.max_steps)
    C.print_plan(plan, stats, n_steps)
    if a.dry_run:
        print("dry run: nothing loaded, nothing trained")
        return
    if not rows:
        sys.exit("no training examples left after filtering")

    from datasets import Dataset
    from peft import get_peft_model
    from trl import SFTConfig, SFTTrainer

    C.set_seed(plan.seed)
    mode = C.hw_mode(plan)
    print(f"hardware: {mode}")
    if not mode["cuda"] and not plan.tiny:
        sys.exit("No CUDA GPU found. Use a GPU (Colab T4 / local), or --tiny-model for a CPU smoke test.")

    model = C.load_base(plan, mode)
    C.enable_checkpointing(model)
    model = get_peft_model(model, C.lora_config(plan))
    model.print_trainable_parameters()

    args = C.make_args(SFTConfig, **C.common_train_args(plan, mode, n_steps, f"outputs/{plan.run_name}"),
                       completion_only_loss=True)
    trainer = C.make_trainer(SFTTrainer, model=model, args=args, train_dataset=Dataset.from_list(rows),
                             processing_class=tok, callbacks=[C.make_loss_callback(C.LOG_DIR / f"{plan.run_name}_loss.csv")])
    if mode["fp16"]:
        print(f"fp32 master weights for {C.force_fp32_trainables(trainer.model)} adapter tensors")

    with C.RunMeter() as meter:
        trainer.train()
    C.save_adapter(trainer.model, tok, plan.adapter_out)
    meta = C.write_meta(plan, stats, meter, trainer, {"data": data_path})
    print(f"SFT done in {meter.result()['train_minutes']} min -> {plan.adapter_out}; meta {meta}")


if __name__ == "__main__":
    main()
