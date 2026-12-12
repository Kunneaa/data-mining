# CO3029 Assignment Data Mining - 261: Personalized Paper Reading Prioritization

Reproducible Data Mining pipeline for the private Kaggle competition **Assignment Data Mining - 261**: give each of 596 new papers a reading `priority` for one researcher, where `0` means "do not read". It combines the four approaches taught in the course (association rules, clustering, classification, regression) in a two-level stack. The technical report is [`REPORT.md`](REPORT.md).

```bash
uv sync
# put train.csv, Test.csv and Submission.csv from the competition Data tab into data/raw/
PAPER_PRIORITY_REPORTS_DIR=$(mktemp -d) uv run --env-file configs/e5-avg3.env paper_priority
shasum -a 256 artifacts/submission.csv   # d1b70e2c… (§4)
```

| Course Rules §5 | Section |
|---|---|
| Input files and sources | §2 |
| Environment, versions, seeds | §3 |
| Commands, and reproduction of the selected submissions | §4 |
| Validation procedure and expected results | §5 |
| Hardware, run time, limitations | §3, §8 |

## 1. Repository layout

```
src/paper_priority/
  app/main.py              # entry point: `uv run paper_priority`
  modules/datasets/        # raw loading, incl. the parser for the broken quoting of Test.csv
  modules/preprocessing/   # metadata cleaning, train + test frame
  modules/featurize/       # TF-IDF, SVD, clusters, title embeddings, fold features, Apriori itemsets
  modules/modeling/        # Level-1 block: ordinal LogisticRegression + Ridge
  modules/evaluation/      # competition metric, 298-paper split simulation, cutoff selection, corrected t-test
  modules/training/        # 3x5 repeated CV stacking, Level-2 learners, extra title blocks, submission
  modules/reporting/       # tables and figures of REPORT.md
  shared/                  # settings (environment or .env), logging
configs/                   # one *.env per reproducible submission
scripts/                   # cache builders, validation checks, report tables (§6)
data/raw/                  # Kaggle files (not in git)
artifacts/                 # committed title-embedding and fine-tuned-encoder caches; submission.csv is generated
reports/                   # submissions/ (exact uploaded CSVs), tables/, figures/
docs/                      # dev-guide.md (repository rules), public-observations.md (uploads made only to observe)
tests/                     # pytest, one folder per module
```

The git tag `archive/full-experiments` keeps the fuller report and the code, configurations and caches removed on 2026-12-12. Some earlier experiments had already lost their code and cannot be rerun (REPORT Appendix A).

## 2. Input data

| File (competition **Data** tab → `data/raw/`) | Content | `sha256` |
|---|---|---|
| `train.csv` | 2,494 labelled papers | `d591c126e1a7554895a72749f04ea95be199526d1b05ebe42803783d8be4822a` |
| `Test.csv` | 596 papers | `61d655b2512d8bd27ec593e8a149e172e0e3283e618e1ea0b5840e5f717399d6` |
| `Submission.csv` | sample file, 596 ids | `28bd7d7fc802301f599d3b4066379f1ba3d4f97b2089b2f9bbac2fe63fc4fae6` |

- The competition is private (data licence CC BY-NC-SA 4.0), so the files are not redistributed here.
- `Test.csv` does not quote fields that contain commas, so `pd.read_csv` fails; `parse_broken_test_csv` rebuilds all 596 rows.
- Only the `id` order of `Submission.csv` is used. Our copy was re-created from the `Test.csv` ids, because an early version of the pipeline overwrote it; the official download works as well.
- No reproducible configuration uses external data. The pretrained encoders are listed in §7.

## 3. Environment

- [uv](https://docs.astral.sh/uv/) with Python **3.14** (`.python-version`) and the versions locked in `uv.lock`: `numpy 2.5.3`, `pandas 2.3.3`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `matplotlib 3.11.2`, `pydantic-settings 2.16.3`.
- Random seed `42` everywhere (`PAPER_PRIORITY_SEED`). Every setting can be overridden through the environment or `.env` (`.env.example`).
- Hardware: Apple M1 Pro (10 cores, 32 GB RAM), macOS 27.2, CPU only. A run takes 2–5 minutes, the tests about a minute.
- **Determinism.** With the default thread settings, every file of §4 is reproduced byte for byte on this machine. With one BLAS/OpenMP thread, or on another platform, the files with the e5-large block can reorder a few near-tied papers (Spearman `≥ 0.9999`); a Linux/arm64 replay of F kept 346 papers, 345 of them in common.

## 4. Reproduce the submissions

Run from the repository root. Every run overwrites `artifacts/submission.csv`.

```bash
PAPER_PRIORITY_REPORTS_DIR=$(mktemp -d) uv run --env-file configs/<name>.env paper_priority
shasum -a 256 artifacts/submission.csv
```

| `configs/<name>.env` | File in `reports/submissions/` | Kaggle submission | Public | Expected `sha256` |
|---|---|---|---:|---|
| `e5-bgeft` (F) | `2026-11-25-e5-bgeft-keep058.csv` | `58870182`, **final set** | 0.66474 | `320979c8f5ad64d2410102ebf994d9b13d30debac4526d17fc271eb3bc02b8ff` |
| `e5-bgeft-keep064` (F, wider cutoff) | `2026-11-25-e5-bgeft-keep064.csv` | `58878143`, **final set** | 0.66452 | `53092dc4355f68479bd63815225c76dfdee300f4d12222f3da43d9f66557048b` |
| `e5-avg3` (AVG3) | `2026-12-03-f-avg3-s42.csv` | `59323710`, **final set** | 0.66310 | `d1b70e2c9e8fb602008ae47eae4af1a56f618487f106a083df1e77b0d2085c3d` |
| `v4` (all defaults) | `2026-11-18-v4-keep056.csv` | `58539814`, baseline of the report | 0.65318 | `83492dcdb23729b5271d4e8e6dcd1954fe311110521143a6cdd04a414490e558` |

- `uv run paper_priority` without a configuration runs v4 and rewrites the tracked `reports/tables/` and `reports/figures/`, which document v4. The other configurations should write to a temporary `PAPER_PRIORITY_REPORTS_DIR`, as above.
- Do not change `PAPER_PRIORITY_ARTIFACTS_DIR`: the committed caches are read from `artifacts/`.
- The other CSVs in `reports/submissions/` are earlier or observation-only uploads, kept unchanged. Four of them have a configuration at the tag `archive/full-experiments` (`e5ext-keep056`, `e5-qwen4b-tuned`, `e5large-keep056`, `e5large-keep060`); the six files of 2026-11-29 have none. Kaggle identifiers are in REPORT §5.5 and [`docs/public-observations.md`](docs/public-observations.md).

**Switches.** All are off by default; the configurations combine them.

| Variable | Effect |
|---|---|
| `PAPER_PRIORITY_EXTRA_BLOCKS=e5_large_t` | adds a 13-column Level-1 + k-NN block on e5-large title embeddings |
| `PAPER_PRIORITY_FT_BLOCK=<key>` | adds four out-of-fold `P(y>k)` columns of a title encoder fine-tuned inside each fold, read from `artifacts/title_ft_<key>_s<seed>.npz` |
| `PAPER_PRIORITY_KEEP=<ratio>` | fixes the share of recommended papers instead of calibrating it |
| `PAPER_PRIORITY_PARTNER_BLEND=<key>` | averages the final ranks with a second model's, read from `artifacts/<key>_preds.npz` (no such cache is committed) |
| `PAPER_PRIORITY_ANALYSIS=1` | adds the nested cutoff check, the group ablation and the out-of-fold tables; the submission is unchanged (about 20 min) |
| `PAPER_PRIORITY_COMPARE_ONLY=1` | with analysis on, skips the group ablation |

**Rebuilding the fine-tuned caches.** PyTorch is not a project dependency, and fine-tuning on a GPU is not bit-reproducible, so the committed caches are the reference and a rebuilt cache gives a slightly different file. The builder refuses to overwrite a cache; write to another `PAPER_PRIORITY_ARTIFACTS_DIR` to compare.

```bash
uv run --with torch --with sentence-transformers python scripts/build_ft_title_oof.py --model bge_small   # or bge_base; deberta_v3_base also needs --with sentencepiece --with protobuf
uv run python scripts/average_ft_caches.py --help   # AVG3 = mean of the three
```

## 5. Validation and expected results

- **Protocol.** 3×5 repeated stratified cross-validation (by `venue + Label`, seed 42) over the 2,494 training papers. Papers with `id < 713` never appear in the test range; they are trained with weight 0.7 and not scored. Every metric uses the 1,781 papers with `id >= 713`.
- **Cutoff.** `beta ∈ {0, 0.25, 0.5}` and `keep ∈ {0.50..0.64}` maximise the mean score over 200 simulated 298-paper splits. Nesting this search in 5 outer folds gives `0.6032` against `0.6046`.
- **Reading the numbers.** The pool was used throughout development, and Level-2 sees an indirect dependency on evaluation-fold labels, so these are screening estimates (REPORT §5.1). Strict outer holdouts are in REPORT §5.2.

| Stage (v4, `reports/tables/validation_summary.csv`) | Score | Q | R | 298-paper splits | AUC(y>1) |
|---|---:|---:|---:|---:|---:|
| Recommend all, unranked | 0.4917 | 0.3260 | 1.0000 | 0.4948 ± 0.0224 | 0.5000 |
| Clustering only | 0.4982 | 0.4176 | 0.6172 | 0.5082 ± 0.0236 | 0.5954 |
| Association rules only | 0.5594 | 0.4674 | 0.6966 | 0.5732 ± 0.0206 | 0.7343 |
| TF-IDF only | 0.5830 | 0.4888 | 0.7221 | 0.5973 ± 0.0210 | 0.7584 |
| Embeddings only | 0.5849 | 0.4978 | 0.7089 | 0.5977 ± 0.0213 | 0.7599 |
| Final ensemble, no cutoff | 0.5324 | 0.3628 | 1.0000 | 0.5563 ± 0.0193 | 0.8039 |
| **Final ensemble, calibrated** | **0.6046** | 0.5084 | 0.7457 | **0.6186 ± 0.0209** | **0.8039** |

| Configuration, seeds 42 / 43 / 44 | AUC(y>1) | 298-paper splits |
|---|---|---|
| v4 | `0.8039 / 0.8035 / 0.7982` | `0.6186 / 0.6175 / 0.6173` |
| F (`e5-bgeft`) | `0.8303 / 0.8305 / 0.8260` | `0.6287 / 0.6284 / 0.6276` |

To regenerate the analysis tables of REPORT §5 (`PYTHONHASHSEED=0` removes differences of about `1e-9` between runs):

```bash
PYTHONHASHSEED=0 PAPER_PRIORITY_ANALYSIS=1 uv run paper_priority
uv run python scripts/subgroup_diagnostics.py
uv run python scripts/build_dm_tables.py
```

## 6. Scripts

Run as `uv run python scripts/<name>.py`; `--help` lists the options.

| Script | Purpose |
|---|---|
| `build_dm_tables.py` | itemset rules and title-only topic clusters (tables and Figure 5) |
| `subgroup_diagnostics.py` | error tables by venue, rating and title length |
| `compare_runs.py` | pre-registered acceptance rule between two analysis runs, fold by fold |
| `early_rows_check.py` | the same comparison on the 713 training papers outside the scored pool |
| `pseudo_test.py` | whole pipeline on a hidden quarter of the pool |
| `outer_validation.py`, `compare_holdout_sets.py` | strict holdout of 596 papers, and comparison of candidate final sets on it |
| `final_set_sim.py` | expected best Private score of each set of three files |
| `build_ft_title_oof.py`, `check_ft_title_oof.py`, `average_ft_caches.py` | fine-tuned-encoder caches, their label-leak check, and their mean |
| `build_partner_cache.py` | converts a second model's predictions for `PAPER_PRIORITY_PARTNER_BLEND` |
| `check_structure.py` | repository structure rules |

Checks: `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run lint-imports`. The tests cover the metric against the Evaluation page, the cutoff search against an exhaustive scan, label-flip leakage checks, and an end-to-end run on synthetic data that needs no Kaggle file.

## 7. External resources (Rules §7)

| Pretrained encoder | Licence | Used in |
|---|---|---|
| [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) | Apache-2.0, MIT | all files, frozen (`artifacts/title_embeddings_cache.npz`) |
| [`intfloat/e5-large-v2`](https://huggingface.co/intfloat/e5-large-v2) | MIT | the final set, frozen (`artifacts/title_emb_e5_large_t.npz`) |
| `BAAI/bge-small-en-v1.5` | MIT | F, fine-tuned inside each fold |
| [`BAAI/bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5), [`microsoft/deberta-v3-base`](https://huggingface.co/microsoft/deberta-v3-base) | MIT | AVG3, fine-tuned inside each fold |

**Use of test metadata.** TF-IDF vocabularies, SVD, clusterings, the co-author graph, block positions and title embeddings are computed on train and test metadata together, without labels. No test label or leaderboard score is used as a feature. Resources used only by experiments are cited in REPORT §6.5.

## 8. Known limitations

1. **Exclusion is the bottleneck.** `lics` and `cav` hold 249 of the 269 worthwhile papers that v4 excludes; per-venue cutoffs or models do not help (REPORT §5.3).
2. **Split variance.** Each leaderboard half has 298 papers, with a simulated standard deviation of about 0.02.
3. **Shared dependency.** All three final files use a fine-tuned block whose cache cannot be rebuilt bit for bit. Its test rows average 25 models and its out-of-fold rows 5, which cross-validation cannot see.
4. **Missing caches.** Without its cache the base or e5-large block falls back to zeros with a warning (`set to 0` in the log) and the file changes; the fine-tuned block stops with an error instead.
5. **Base embedding cache.** It was built by an earlier encoder whose tokenizer is not in the repository; recomputing it changes 69 of 3,090 titles and swaps 4 papers in v4, so keep the committed cache.
6. **Export details.** Priorities tied after rounding are separated by array position, and the keep quantile is taken before front-matter papers are removed. Both are part of the submitted files.
