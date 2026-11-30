# A2 training pipeline: QLoRA SFT, then DPO on correct-vs-wrong citations

Everything here reads its settings from `harness/config.yaml` (`training:` block, `seeds`),
so the budget is identical for every group. Nothing under `harness/` is modified.

```
harness.build_sft_data --> data_sft.jsonl  + data_sft.dpo_seed.jsonl
harness.leakage_check  --> must print "OK"
train.build_dpo_pairs  --> data_dpo.jsonl (+ .meta.jsonl, .stats.json)
harness.leakage_check  --> again, on data_dpo.jsonl
train.train_sft        --> adapters/a1_sft        (A1 result; stage 1 of A2)
train.train_dpo        --> adapters/a2            (continues from adapters/a1_sft)
train.plot_loss        --> train/logs/loss.png
harness.evaluate --adapter A2 --adapter-path adapters/a2
```

## Files

| File | Purpose |
| --- | --- |
| `build_dpo_pairs.py` | seed rows -> `{prompt, chosen, rejected}` pairs (deterministic, seed 13) |
| `train_sft.py` | TRL `SFTTrainer`, prompt/completion format, loss on the reply only |
| `train_dpo.py` | TRL `DPOTrainer`, policy = base (nf4) + trainable SFT adapter |
| `common.py` | config, length filter, model loading, CSV/meta logging, TRL-drift guards |
| `plot_loss.py` | matplotlib PNG from the loss CSVs |
| `logs/<name>_loss.csv`, `<name>_meta.json` | per-step loss; GPU, wall-clock, peak memory, versions |

## Commands

### Data (any machine, no GPU, about 5 min: the harness builds 1,851 prompts with BM25)

```bash
python -m harness.build_sft_data --out data_sft.jsonl
python -m harness.leakage_check data_sft.jsonl data_sft.dpo_seed.jsonl
python -m train.build_dpo_pairs                    # prints counts per negative kind
python -m harness.leakage_check data_dpo.jsonl
```

### Colab (T4, recommended for the real run)

```bash
!git clone <your repo> qanoonarena && %cd qanoonarena
!pip install -q -r requirements-train.txt matplotlib
!python -m harness.build_sft_data --out data_sft.jsonl && python -m harness.leakage_check data_sft.jsonl
!python -m train.build_dpo_pairs && python -m harness.leakage_check data_dpo.jsonl
!python -m train.train_sft          # -> adapters/a1_sft
!python -m train.train_dpo          # -> adapters/a2
!python -m train.plot_loss
!python -m harness.evaluate --group G07 --memory M0 --adapter A2 --adapter-path adapters/a2 --split dev --limit 10
```

Colab free sessions can disconnect: copy `adapters/a1_sft` to Drive before starting DPO.

### Local Windows, 6 GB NVIDIA GPU

bitsandbytes 4-bit needs a CUDA build of torch and a bitsandbytes release with Windows wheels
(`pip install bitsandbytes>=0.43`; `requirements.txt` only installs it on Linux). Then use the
same commands as above in PowerShell. If a step runs out of memory, run it on Colab instead; do
not lower `max_seq_len` (that would be a deviation to log in `DEVIATIONS.md`).

### Check before you commit hours of GPU time

```bash
python -m train.train_sft --dry-run                 # plan, example counts, token lengths; loads no model
python -m train.train_sft --max-steps 5             # real model, 5 optimizer steps: read seconds_per_step in the meta
python -m train.train_dpo --max-steps 5
# CPU smoke test of the whole code path with the cached Qwen2.5-0.5B (no GPU, no 4-bit):
python -m train.train_sft --tiny-model --max-steps 2 --max-examples 16
python -m train.train_dpo --tiny-model --max-steps 2 --max-examples 16
```

On CPU one optimizer step (8 sequences of ~1.5k tokens) takes about 4 to 5 minutes even for the 0.5B
model, so for a quick smoke test pass `--data` with a few short examples. Dataset tokenization
also has a fixed start-up cost of a couple of minutes per stage on slow machines.

`--tiny-model` writes to `adapters/tiny_*` and `train/logs/tiny_*` so it never overwrites real
outputs. `--max-examples`, `--max-seq-len`, `--seed`, `--max-steps` are for smoke tests; the meta
JSON lists them under `config_overrides`, so a submitted adapter should have an empty list.

## Settings

| Setting | Value | Source |
| --- | --- | --- |
| epochs (SFT) | 2 | config `epochs` |
| epochs (DPO) | 1 | fixed here (config has no DPO epoch count; matches the notebook) |
| LoRA | r 16, alpha 32, dropout 0.05, all attention + MLP projections | config + notebook targets |
| learning rate | SFT 2e-4, DPO 5e-5 (cosine, 3% warm-up) | config |
| DPO beta | 0.1 | config |
| `max_seq_len` | 2048 | config |
| `max_train_examples` | 2000 (the train split has 1,851 gold turns) | config |
| seed | 13 (`seeds[0]`) | config |
| precision | nf4 4-bit base, fp16 compute and AMP, fp32 adapter weights | T4 has no bf16 |
| batch | 1 per device x 8 gradient accumulation = effective 8 | fits 6 GB / T4 |
| memory savers | gradient checkpointing (non-reentrant), `use_cache=False` | |

**Why batch 1 x 8.** A prompt is about 1,500 tokens (up to 2,048). With 4-bit weights (~2.5 GB for
a 4B model) the activations of even one 2k-token sequence plus the 151k-word logits take most of
the remaining memory on a 6 GB card, so the micro-batch is 1 and accumulation restores an
effective batch of 8, the value used in the course notebook.

**Over-long examples.** About 11% of the training prompts (judgment questions with long
retrieved documents) exceed 2,048 tokens. TRL truncates from the right, which would cut off the
answer being trained on, so those examples are dropped (`--overlength drop`, default). The
count is printed and stored in the meta JSON (`over_max_seq_len`). `--overlength keep` disables
the filter. Note this is a choice to document in `MODEL_CARD.md`.

**DPO reference model.** `train_dpo.py` passes the SFT adapter as the trainable policy and no
`ref_model`. With TRL >= 1.x and peft >= 0.20 TRL keeps a frozen copy of the SFT adapter as the
reference. Older versions (the `trl<1` pinned in `requirements-train.txt`) disable the adapter
for the reference pass, so the reference is the plain base model. The meta JSON field
`reference_policy` states which one your run used; mention it in the report.

## How the DPO pairs are made (`build_dpo_pairs.py`)

`chosen` is the gold reply JSON. `rejected` is the same JSON shape with a wrong citation, built
deterministically from the seed (the random stream of each pair depends only on
`seed|session_id|turn`, not on file order or the cap). For wrong-citation negatives the answer
text is left unchanged, so the only difference DPO sees is the cited id.

| Kind | Applies to | Rejected side |
| --- | --- | --- |
| `statute_neighbour` | statute gold | a close section of the same Act, chosen among the 4 nearest by section number that are not gold (PPC-379 -> PPC-380 / PPC-411) |
| `judgment_in_context` | SHC gold | another SHC case that the retriever also put in the prompt (50% chance when one exists) |
| `judgment_random` | SHC gold | another real SHC case id |
| `abstain_overconfident` | abstain gold | confident answer, `abstain=false`, one wrong citation (a document from the prompt if any) |
| `false_abstain` | answerable gold, at most 15% (default 10%) | "I am not sure ...", no citations, `abstain=true` |

Every rejected citation exists in the corpus and is disjoint from the turn's gold citations
(enforced in the code and tested in `tests/test_dpo_pairs.py`). Gold turns with several
citations get all of them replaced. `data_dpo.meta.jsonl` records the kind and both citation
lists of every pair; `data_dpo.stats.json` has the counts. Document these rules in `MODEL_CARD.md`
(Step 3 grades the pair quality).

## Time estimates (rough; measure with `--max-steps 5`)

Not measured on the target hardware. Order of magnitude for Qwen3-4B, 1,636 usable SFT examples
of about 1.5k tokens, effective batch 8:

| Stage | Steps | Colab T4 (16 GB) | 6 GB laptop GPU |
| --- | --- | --- | --- |
| SFT, 2 epochs | ~409 | roughly 2.5 to 5 h | similar or slower, may not fit |
| DPO, 1 epoch | ~205 | roughly 3 to 6 h (policy + reference pass on 2 sequences per pair) | likely out of memory; use Colab |

The step timer in `train/logs/*_meta.json` (`seconds_per_step`) gives the real figure after a
5-step trial. Use the dry-run step count times that number.

## Version notes

* Written against current TRL (`SFTConfig`/`SFTTrainer`, `DPOConfig`/`DPOTrainer`,
  `processing_class=tokenizer`); settings the installed version does not know are skipped with a
  printed note (`max_prompt_length` was removed in TRL 1.x, for example).
* Exercised on CPU with trl 1.19, peft 0.22, transformers 5.16 and `--tiny-model`. The GPU/4-bit
  path (bitsandbytes, fp16 AMP, T4 memory) has not been run in this repository's development
  environment.
