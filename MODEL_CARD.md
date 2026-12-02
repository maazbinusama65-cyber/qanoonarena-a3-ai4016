# MODEL_CARD.md — Group G029, training type A2 (QLoRA SFT then DPO) — **only the SFT stage is trained so far**

> **Status (2 Dec 2026).** Stage 1 (SFT, called A1 in the results) finished on a Colab T4 and its adapter was evaluated in the chatbot.
> Stage 2 (DPO) was started and lost when the free GPU quota ended, so there is **no A2 adapter**; every "trained" result below is the SFT adapter only.

## Adapter
| Item | Value |
| --- | --- |
| Download link (Hugging Face or Google Drive) | https://drive.google.com/drive/folders/1ExbSd2axfkfJS4O4b8tBZvaLXn1QjEOX?usp=sharing (SFT adapter `a1_sft`, 132 MB; anyone with the link can view) |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from harness/config.yaml) |
| Method | QLoRA SFT (done) then DPO (**not run to completion**) |
| Adapter hash (harness `file_hash` of `adapters/a1_sft`) | `b7675f1d2bad` (SFT adapter only; it is the `adapter_hash` in the A1 run manifests in `results/`) |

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

## Results on the practice set (seed 13 only, 95% bootstrap CI over conversations)
Real `hf`-backend runs on the 100-turn dev set (4-bit, laptop RTX 3050). One seed, so no seed spread. A1 = this SFT adapter.

| Version | Score | Accuracy | Citation F1 | Abstain F1 | Memory recall |
| --- | --- | --- | --- | --- | --- |
| M0+A0 (baseline) | 61.61 [53.98, 69.17] | 0.65 | 0.51 | 0.61 | 0.30 |
| M0+A1 (SFT only) | 61.62 [56.21, 67.08] | 0.55 | 0.53 | 1.00 | 0.12 |
| M3+A0 | 91.30 [85.75, 96.04] | 0.89 | 0.90 | 0.90 | 0.90 |
| M3+A1 | 93.08 [88.30, 96.83] | 0.87 | 0.94 | 1.00 | 0.93 |

Training effect of SFT (A1 vs A0): +1.07 points, 95% CI [-2.84, +5.38], so no detectable change in the composite. The adapter teaches refusing correctly (abstain F1 1.00, T5 accuracy 1.00) and removes the `[SHC-id] Title...` citation-format slip, but accuracy on T2 judgment questions falls (0.75 to 0.60) and, without memory, on T4 (0.35 to 0.10).

## Known failure cases (error codes from the assignment; labels in `ERRORS.csv`)
1. **DEV-T2-0031, M3+A1 (E5, right case wrong content).** Q: outcome in an execution first appeal decided 16 March 2021. Cited SHC-150237 (correct) but answered "The court's decision: dismissed"; the court allowed the appeal. The adapter produces short templated answers on judgment questions.
2. **DEV-T2-0033, M3+A1 (E5).** Q: which provisions were considered in a Circuit Hyderabad case decided 4 February 2021. Cited SHC-149333 (correct) but answered "The court considered PPC-34"; the gold provision is 302.
3. **DEV-T3-0058, M3+A1 (E5).** TPA-63 and TPA-70 were both retrieved; the model answered and cited TPA-70 ("accession to mortgaged property") instead of TPA-63.
4. **DEV-T1-0010, M3+A1 (E1).** "Which section of the PPC deals with hurt?" The retriever never surfaced PPC-332; the model answered s.337 with no citation.
5. **DEV-T3-0054, M3+A1 (E1).** The matter facts were remembered correctly but PPC-124A was not retrieved; the model invented s.108 ("Prohibition of sale of intoxicating liquor").

## DPO failure and the change made (not yet re-run)
The first DPO attempt (TRL 0.29.1, Colab T4) stopped with a CUDA out-of-memory error in step 2, inside TRL's reference
log-prob computation: two ~2k-token sequences over the 152k-word vocabulary give logits of about 2.5 GB, and TRL computes
them for the policy and again for the reference in every step. `train/train_dpo.py` now sets `precompute_ref_log_probs=True`
with batch size 1, so the frozen reference (a copy of the SFT adapter) is run once up front and its log-probs are stored.
The DPO loss is unchanged; only the memory use per step drops. This has not been run on a GPU yet. An earlier attempt
to use `use_logits_to_keep` was dropped because TRL 0.29.1 has no such option.
