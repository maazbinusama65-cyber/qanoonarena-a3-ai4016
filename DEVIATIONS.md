# DEVIATIONS.md — Group G00 (placeholder id)

No changes were made to `harness/` or `harness/config.yaml`: model, retrieval, budgets, training limits and the 3 seeds are as given.

Things a reader must know (not config changes, but they affect what the results mean):

1. **Hardware.** Training and the final `hf` evaluation runs were not possible on the development laptop (RTX 3050 6 GB, CPU-only torch). They are run on Colab T4 with the same pinned model and the shipped notebook/scripts. Any result file in `results/` made with `--backend mock` only checks the pipeline and must not be read as a score. See the status table in the README for which runs are real.
2. **Placeholder group id.** `G00` is used in file names until the real id is known.
3. **Group-specific additions** are confined to `agent/` (M3 memory, citation checker), `train/` (A2 pipeline), `tests/`, `contrib/`, and the docs.
