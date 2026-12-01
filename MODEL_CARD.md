# MODEL_CARD.md — Group G029, training type A2 (QLoRA SFT then DPO) — **only the SFT stage is trained so far**

> **Status (2 Dec 2026).** Stage 1 (SFT) finished on a Colab T4 and its adapter exists (`adapters/a1_sft`).
> Stage 2 (DPO) was started once and ran out of GPU memory; a memory fix is pushed but DPO has **not** completed,
> so there is **no A2 adapter** and no evaluation result for any trained version yet. Rows marked "not run" are empty on purpose.

## Adapter
| Item | Value |
| --- | --- |
| Download link (Hugging Face or Google Drive) | Not uploaded. SFT adapter (132 MB) is on the group's Google Drive (`qa_out/adapters/a1_sft`); link to be added before submission |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from harness/config.yaml) |
| Method | QLoRA SFT (done) then DPO (**not run to completion**) |
| Adapter hash (harness `file_hash` of `adapters/a1_sft`) | `b7675f1d2bad` (SFT adapter only; the A2 hash will be in the run manifest) |

## Training data
| Item | Value |
| --- | --- |
| Source | `python -m harness.build_sft_data` on the train split |
| Number of SFT examples | 1,851 built; 215 exceeded `max_seq_len` 2048 and were dropped (TRL would cut the answer off); **1,636 used** |
| Leakage check passed | `OK: no overlap with evaluation questions.` (on `data_sft.jsonl`, `data_sft.dpo_seed.jsonl` and `data_dpo.jsonl`) |
| A2 only: number of preference pairs | 1,851 built (cap 2000); the over-length filter leaves about 1,636 for DPO |
| A2 only: how the rejected answers were made | Same JSON as the gold reply with a wrong citation: `statute_neighbour` 1,177 (a nearby section of the same Act), `judgment_random` 278, `judgment_in_context` 42 (another case in the prompt), `abstain_overconfident` 187 (confident answer where the gold abstains), `false_abstain` 167 (needless "I am not sure"). Every rejected citation exists in the corpus and is disjoint from the gold. Rules and tests: `train/README.md`, `tests/test_dpo_pairs.py` |

## Settings (must match harness/config.yaml)
| Setting | Value |
| --- | --- |
| Epochs | SFT 2 (410 optimizer steps); DPO 1 (not completed) |
| LoRA r / alpha / dropout | 16 / 32 / 0.05, all attention and MLP projections |
| Learning rate (SFT) | 2e-4 (cosine, 3% warm-up) |
| DPO beta and learning rate (A2) | 0.1 and 5e-5 (not completed) |
| Max sequence length | 2048 |
| Seed | 13 |
| Batch | 1 per device × 8 gradient accumulation = effective 8 |
| Precision | nf4 4-bit base, fp16 compute (T4 has no bf16) |
| Overrides | none (`config_overrides` is empty in `train/logs/sft_meta.json`) |
| Software | torch 2.14.1+cu130, transformers 5.22.1, trl 0.29.1, peft 0.21.2 |

## Cost
| Item | Value |
| --- | --- |
| GPU | Tesla T4, 14.56 GB usable |
| Training time (wall clock) | SFT 181.8 min (26.6 s per step); DPO not completed |
| GPU-hours | about 3.0 (SFT only) plus the aborted DPO attempt (not measured) |
| Peak GPU memory (SFT) | 6.86 GB allocated, 14.07 GB reserved |

## Training curves
![SFT loss](train/logs/loss.png)

SFT training loss fell from 2.00 at step 1 to 0.11 at step 410 (mean over each block of 50 steps: 0.47, 0.21, 0.19, 0.16, 0.14,
0.12, 0.12, 0.12, 0.08). Data: `train/logs/sft_loss.csv`. There is no held-out loss in this run, so the curve shows fit to the
training set, not generalisation. No DPO reward-margin plot exists (DPO did not complete).

## Results on the practice set (mean of 3 seeds)
Not run. No scored evaluation of any version exists yet (no `results/` files from the `hf` backend).

| Version | Score | Accuracy | Citation F1 |
| --- | --- | --- | --- |
| M0+A0 | not run | not run | not run |
| M0+A2 | not run | not run | not run |

## Known failure cases
None recorded: this needs scored runs and their traces.

## DPO failure and the change made (not yet re-run)
The first DPO attempt (TRL 0.29.1, Colab T4) stopped with a CUDA out-of-memory error in step 2, inside TRL's reference
log-prob computation: two ~2k-token sequences over the 152k-word vocabulary give logits of about 2.5 GB, and TRL computes
them for the policy and again for the reference in every step. `train/train_dpo.py` now sets `precompute_ref_log_probs=True`
with batch size 1, so the frozen reference (a copy of the SFT adapter) is run once up front and its log-probs are stored.
The DPO loss is unchanged; only the memory use per step drops. This has not been run on a GPU yet. An earlier attempt
to use `use_logits_to_keep` was dropped because TRL 0.29.1 has no such option.
