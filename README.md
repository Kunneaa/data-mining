# CO3029 Assignment Data Mining - 261: Personalized Paper Reading Prioritization

Reproducible Data Mining pipeline for the private Kaggle competition **Assignment Data Mining - 261**: give each of 596 new papers a reading `priority` for one researcher, where `0` means "do not read". It combines the four approaches taught in the course (association rules, clustering, classification, regression) in a two-level stack. The technical report is [`REPORT.md`](REPORT.md).

```bash
uv sync
mkdir -p data/raw
# put train.csv, Test_fixed.csv and Submission.csv from the competition Data tab into data/raw/
PAPER_PRIORITY_REPORTS_DIR=$(mktemp -d) uv run --env-file configs/blend-avg3-pkgv2.env paper_priority
shasum -a 256 artifacts/submission.csv   # 2a7def3d… = the final blend (§4)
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
configs/                   # three final configurations (F, AVG3, Blend)
scripts/                   # cache builders, validation checks, report tables (§6)
data/raw/                  # Kaggle files (not in git)
artifacts/                 # embedding, fine-tuned and Package V2 caches, plus the generated submission.csv
reports/                   # submissions/ (three final CSVs), tables/ and figures/ (report evidence)
docs/                      # dev-guide.md (repository rules), public-observations.md (uploads made only to observe)
tests/                     # pytest, one folder per module
```

The git tag `archive/full-experiments` keeps the fuller report and the code, configurations and caches removed on 2026-12-12 and 2026-12-13. Some earlier experiments had already lost their code and cannot be rerun (REPORT Appendix A).

## 2. Input data

| File (competition **Data** tab → `data/raw/`) | Content | `sha256` |
|---|---|---|
| `train.csv` | 2,494 labelled papers | `d591c126e1a7554895a72749f04ea95be199526d1b05ebe42803783d8be4822a` |
| `Test.csv` | 596 papers | `61d655b2512d8bd27ec593e8a149e172e0e3283e618e1ea0b5840e5f717399d6` |
| `Test_fixed.csv` | the same 596 papers, replaces `Test.csv` on Kaggle since 2026-12-04 | `6114a9cad2c614daaadbcc857008266d290ce10450ac352f12aa8641e05d0c6c` |
| `Submission.csv` | sample file, 596 ids | `28bd7d7fc802301f599d3b4066379f1ba3d4f97b2089b2f9bbac2fe63fc4fae6` |

- The competition is private (data licence CC BY-NC-SA 4.0), so the files are not redistributed here.
- Either test file works; `Test.csv` is used when both are present. The original `Test.csv`, with which our submitted files were made, does not quote fields that contain commas, and `parse_broken_test_csv` rebuilds its 596 rows. `Test_fixed.csv` corrects the quoting and decodes the HTML entities of 15 titles. The pipeline already did both, so every feature and every submission is the same with either file.
- Only the `id` order of `Submission.csv` is used. Our copy was re-created from the `Test.csv` ids, because an early version of the pipeline overwrote it; the official download works as well.
- External data: only the `blend-avg3-pkgv2` configuration uses any, through the committed predictions of Package V2 (§7). The pretrained encoders are listed in §7.

## 3. Environment

- [uv](https://docs.astral.sh/uv/) with Python **3.14** (`.python-version`) and the versions locked in `uv.lock`: `numpy 2.5.3`, `pandas 2.3.3`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `matplotlib 3.11.2`, `pydantic-settings 2.16.3`.
- Random seed `42` everywhere (`PAPER_PRIORITY_SEED`). Every setting can be overridden through the environment or `.env` (`.env.example`).
- Hardware: Apple M1 Pro (10 cores, 32 GB RAM), macOS 27.2, CPU only. A run takes 2–5 minutes, the tests about a minute.
- **Determinism.** With the default thread settings, every file of §4 is reproduced byte for byte on this machine. With one BLAS/OpenMP thread, or on another platform, the files with the e5-large block can reorder a few near-tied papers (Spearman `≥ 0.9999`); a Linux/arm64 replay of F kept 346 papers, 345 of them in common.

## 4. Reproduce the three final submissions

Run from the repository root. Choose one configuration from the table. Each run writes `artifacts/submission.csv` and leaves the three original CSVs in `reports/submissions/` intact.

```bash
name=blend-avg3-pkgv2  # or e5-bgeft, e5-avg3
PAPER_PRIORITY_REPORTS_DIR=$(mktemp -d) uv run --env-file "configs/$name.env" paper_priority
shasum -a 256 artifacts/submission.csv
```

| `configs/<name>.env` | File in `reports/submissions/` | Kaggle submission | Public | Expected `sha256` |
|---|---|---|---:|---|
| `e5-bgeft` (F) | `2026-11-25-e5-bgeft-keep058.csv` | `58870182`, **final set** | 0.66474 | `320979c8f5ad64d2410102ebf994d9b13d30debac4526d17fc271eb3bc02b8ff` |
| `e5-avg3` (AVG3) | `2026-12-03-f-avg3-s42.csv` | `59323710`, **final set** | 0.66310 | `d1b70e2c9e8fb602008ae47eae4af1a56f618487f106a083df1e77b0d2085c3d` |
| `blend-avg3-pkgv2` (AVG3 + Package V2, REPORT §5.2.5) | `2026-12-13-blend-avg3-pkgv2-s42.csv` | `59784272`, **final set** | 0.67286 | `2a7def3d636bdbc31b2dd75cd2040012acbf8552e3c712a474b91a766edce9d6` |

**Report baseline.** With all switches off, `uv run paper_priority` runs v4 and regenerates its tracked tables and figures. Use the temporary reports directory shown above for the three final runs. Keep `PAPER_PRIORITY_ARTIFACTS_DIR` at its default so the pipeline can read the committed caches. The original v4 CSV and configuration remain at Git tag `archive/full-experiments`. See REPORT §5.5 for submission history.

**Reading the blend results.** One run builds AVG3 in memory and fits the Package V2 stacking layer on cached predictions from 27 models. It aligns both lists by ID and averages their percentile ranks with equal weights. AVG3 keeps 322 papers and Package V2 keeps 358, so the blend keeps 340. The tables and figures describe AVG3 before this step. Use the log entry `Partner blend OOF [blend]` for the blended score on 200 simulated splits. REPORT §5.2.5 uses 500 paired splits.

**Switches.** All are off by default; the configurations combine them.

| Variable | Effect |
|---|---|
| `PAPER_PRIORITY_EXTRA_BLOCKS=e5_large_t` | adds a 13-column Level-1 + k-NN block on e5-large title embeddings |
| `PAPER_PRIORITY_FT_BLOCK=<key>` | adds four out-of-fold `P(y>k)` columns of a title encoder fine-tuned inside each fold, read from `artifacts/title_ft_<key>_s<seed>.npz` |
| `PAPER_PRIORITY_PARTNER_BLEND=pkg_v2` | enables the rank blend using the cached predictions in `artifacts/pkg_v2_preds.npz` |
| `PAPER_PRIORITY_ANALYSIS=1` | adds the nested cutoff check, the group ablation and the out-of-fold tables; the submission is unchanged (about 20 min) |

**Checking AVG3.** To rebuild the average without training, copy the three seed-42 caches to a temporary folder. The script checks IDs, folds and training targets before averaging each of the four probabilities.

```bash
work=$(mktemp -d)
cp artifacts/title_ft_{bge_small,bge_base,deberta_v3_base}_ft_s42.npz "$work/"
PAPER_PRIORITY_ARTIFACTS_DIR="$work" PAPER_PRIORITY_SEED=42 uv run python scripts/average_ft_caches.py \
  --members bge_small_ft,bge_base_ft,deberta_v3_base_ft
```

**Retraining one encoder.** Use a fresh output folder for each experiment. The builder refuses to overwrite existing caches. GPU training can produce slightly different predictions, so the original caches remain the reference.

```bash
PAPER_PRIORITY_ARTIFACTS_DIR=$(mktemp -d) uv run --with torch --with sentence-transformers python scripts/build_ft_title_oof.py --model bge_small
```

For BGE-base use `--model bge_base`. For DeBERTa use `--model deberta_v3_base` and add `--with sentencepiece --with protobuf` before `python`.

## 5. Validation and expected results

- **Protocol.** 3×5 repeated stratified cross-validation (by `venue + Label`, seed 42) over the 2,494 training papers. Papers with `id < 713` never appear in the test range; they are trained with weight 0.7 and not scored. Every metric uses the 1,781 papers with `id >= 713`.
- **Cutoff.** `beta ∈ {0, 0.25, 0.5}` and `keep ∈ {0.50..0.64}` maximise the mean score over 200 simulated 298-paper splits. Nesting this search in 5 outer folds gives `0.6032` against `0.6046`.
- **Reading the numbers.** The pool was used throughout development, and Level-2 sees an indirect dependency on evaluation-fold labels, so these are screening estimates (REPORT §5.1). Strict outer holdouts are in REPORT §5.1 and Appendices C–D.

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
| AVG3 (`e5-avg3`) | `0.8348 / 0.8339 / 0.8316` | `0.6317 / 0.6310 / 0.6303` |
| Blend (`blend-avg3-pkgv2`) | — | `0.6334 / 0.6322 / 0.6320` |

The last two rows use 500 paired splits, the first two 200 splits; compare within each pair. Seeds 43 and 44 of F, AVG3 and the blend need fine-tuned caches that are not committed.

To regenerate the analysis tables of REPORT §5 (`PYTHONHASHSEED=0` removes differences of about `1e-9` between runs):

```bash
PYTHONHASHSEED=0 PAPER_PRIORITY_ANALYSIS=1 uv run paper_priority
uv run python scripts/subgroup_diagnostics.py
uv run python scripts/build_dm_tables.py
```

## 6. Scripts

Run Python scripts from the repository root with `uv run python scripts/<name>.py`. Sections 4 and 7 give the extra dependencies and commands for training.

| Script | Purpose |
|---|---|
| `build_dm_tables.py` | itemset rules and title-only topic clusters (tables and Figure 5) |
| `subgroup_diagnostics.py` | error tables by venue, rating and title length |
| `pseudo_test.py` | whole pipeline on a hidden quarter of the pool |
| `outer_validation.py` | strict holdout of 596 papers |
| `build_ft_title_oof.py`, `check_ft_title_oof.py`, `average_ft_caches.py` | fine-tuned-encoder caches, their label-leak check, and their mean |
| `build_partner_cache.py` | turns the predictions of `package_v2/` into `artifacts/pkg_v2_preds.npz` |
| `package_v2/train_all.sh` | trains the 27 models of Package V2 from the raw data (§7) |
| `check_structure.py` | repository structure rules |

The scripts that chose the final set (`compare_runs.py`, `early_rows_check.py`, `final_set_sim.py`, `compare_holdout_sets.py`) are no longer needed to rebuild it; their last version is at commit `b9946fc`.

Run `uv run pytest` for the tests, including the three CSV checksums and a full run on synthetic data. The [development guide](docs/dev-guide.md) lists all checks and the command to reproduce v4 and the three submissions against their stored references.

## 7. External resources (Rules §7)

| Pretrained encoder | Licence | Used in |
|---|---|---|
| [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) | Apache-2.0, MIT | all files, frozen (`artifacts/title_embeddings_cache.npz`) |
| [`intfloat/e5-large-v2`](https://huggingface.co/intfloat/e5-large-v2) | MIT | the final set, frozen (`artifacts/title_emb_e5_large_t.npz`) |
| `BAAI/bge-small-en-v1.5` | MIT | F, fine-tuned inside each fold |
| [`BAAI/bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5), [`microsoft/deberta-v3-base`](https://huggingface.co/microsoft/deberta-v3-base) | MIT | AVG3, fine-tuned inside each fold |
| [`allenai/specter2_base`](https://huggingface.co/allenai/specter2_base) (Apache-2.0), [`allenai/scibert_scivocab_uncased`](https://huggingface.co/allenai/scibert_scivocab_uncased) (none on the model card; code repository Apache-2.0), `BAAI/bge-large-en-v1.5`, `intfloat/e5-large-v2`, [`WhereIsAI/UAE-Large-V1`](https://huggingface.co/WhereIsAI/UAE-Large-V1) (MIT) | see left | Package V2 in the blend, fine-tuned inside each fold |

**External metadata.** Only the blend uses it: abstracts, topics, keywords and authors from OpenAlex and Crossref, matched by DOI or title (REPORT §6.5). The committed `artifacts/pkg_v2_preds.npz` is enough to rebuild the submission. To rebuild that cache from the raw data, choose a new artifacts folder so that the committed cache is not touched:

```bash
(
  export PAPER_PRIORITY_ARTIFACTS_DIR="$HOME/pkgv2-rebuild"
  bash scripts/package_v2/train_all.sh && uv run python scripts/build_partner_cache.py
)
```

`train_all.sh` downloads metadata in about an hour and trains the 27 models in about 11 hours on an Apple M1 Pro. On restart it skips completed steps in the same directory. The separate training environment pins PyTorch, LightGBM, CatBoost and XGBoost 3.2.0. The main pipeline uses XGBoost 3.4.1. The last command writes `pkg_v2_preds.npz`.

Optionally set `PACKAGE_V2_CONTACT` to an email address for the metadata APIs. Their responses can change over time. We do not redistribute the abstracts, so rebuilt predictions can differ from the committed cache (REPORT §5.2.5).

**Use of test metadata.** TF-IDF vocabularies, SVD, clusterings, the co-author graph, block positions and title embeddings are computed on train and test metadata together, without labels. No test label or leaderboard score is used as a feature. Resources used only by experiments are cited in REPORT §6.5.

## 8. Known limitations

1. **Exclusion is the bottleneck.** `lics` and `cav` hold 249 of the 269 worthwhile papers that v4 excludes; per-venue cutoffs or models do not help (REPORT §5.3).
2. **Split variance.** Each leaderboard half has 298 papers, with a simulated standard deviation of about 0.02.
3. **Shared dependency.** All three final files use fine-tuned encoders whose caches cannot be rebuilt bit for bit, and AVG3 is half of the blend. Its test rows average 25 models and its out-of-fold rows 5, which cross-validation cannot see.
4. **Missing caches.** Without its cache the base or e5-large block falls back to zeros with a warning (`set to 0` in the log) and the file changes; the fine-tuned block stops with an error instead.
5. **Base embedding cache.** It was built by an earlier encoder whose tokenizer is not in the repository; recomputing it changes 69 of 3,090 titles and swaps 4 papers in v4, so keep the committed cache.
6. **Export details.** Priorities tied after rounding are separated by array position, and the keep quantile is taken before front-matter papers are removed. Both are part of the submitted files.
