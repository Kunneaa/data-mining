# CO3029 Assignment Data Mining - 261: Personalized Paper Reading Prioritization

Reproducible Data Mining pipeline for the private Kaggle competition **Assignment Data Mining - 261**: give each of 596 new papers a reading `priority` for one researcher, where `0` means "do not read". It combines the four approaches taught in the course (association rules, clustering, classification, regression) in a two-level stack. The technical report is [`REPORT.md`](REPORT.md).

**Final result.** Team *để em cố nha sếp* ranked **9th of 28 teams** on the [Private leaderboard](https://www.kaggle.com/competitions/assignment-data-mining-261/leaderboard). Science scored **0.64747**, the highest Private score of our three selected files. Section 4 lists the scores and checksums. [Report §5.5](REPORT.md#55-submission-record) explains how the result compares with local validation.

```bash
uv sync --locked
mkdir -p data/raw
# put train.csv, Test_fixed.csv and Submission.csv from the competition Data tab into data/raw/
out=$(mktemp -d)
bash tests/golden/run_goldens.sh . "$out" verify avg5s science blend
ls "$out"/submission.verify.*.csv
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
configs/                   # three final configurations (AVG5S, Science, Blend)
scripts/                   # cache builders, validation checks, report tables (§6)
data/raw/                  # Kaggle files (not in git)
artifacts/                 # embedding, fine-tuned and Package V2 caches, plus the generated submission.csv
reports/                   # submissions/ (three final CSVs), tables/ and figures/ (report evidence)
docs/                      # dev-guide.md (repository rules), public-observations.md (trial uploads)
tests/                     # pytest, one folder per module
```

Commit `86bc65b` preserves the previous standalone F and AVG3 submissions and their configurations. The git tag `archive/full-experiments` keeps the fuller report and the code, configurations and caches removed on 2026-12-12 and 2026-12-13. Some earlier experiments had already lost their code and cannot be rerun (REPORT Appendix A).

## 2. Input data

| File in `data/raw/` | Content | `sha256` |
|---|---|---|
| `train.csv` | 2,494 labelled papers | `d591c126e1a7554895a72749f04ea95be199526d1b05ebe42803783d8be4822a` |
| `Test.csv` | legacy input, replaced by `Test_fixed.csv` | `61d655b2512d8bd27ec593e8a149e172e0e3283e618e1ea0b5840e5f717399d6` |
| `Test_fixed.csv` | the same 596 papers, replaces `Test.csv` on Kaggle since 2026-12-04 | `6114a9cad2c614daaadbcc857008266d290ce10450ac352f12aa8641e05d0c6c` |
| `Submission.csv` | official template, 596 IDs | `88a1d0ff0b3b00b8a380fe87d1b353e6cdf2045ef06a571c1149e2ffb8e38816` |

- Download `train.csv`, `Test_fixed.csv` and `Submission.csv` from the [competition Data tab](https://www.kaggle.com/competitions/assignment-data-mining-261/data) using an authorized account. The private competition files are excluded from Git.
- Either test file works; `Test.csv` is used when both are present. The original `Test.csv`, with which our submitted files were made, does not quote fields that contain commas, and `parse_broken_test_csv` rebuilds its 596 rows. `Test_fixed.csv` corrects the quoting and decodes the HTML entities of 15 titles. The pipeline already did both, so both produce the same cleaned test rows.
- Only the `id` order of `Submission.csv` is used. The historical template was rebuilt after an early run overwrote the sample (SHA-256 `28bd7d7fc802301f599d3b4066379f1ba3d4f97b2089b2f9bbac2fe63fc4fae6`). Its 596 IDs match the official template in order. Use the official file for a fresh checkout.
- External data: only the `blend-avg3-pkgv2` configuration uses any, through the committed predictions of Package V2 (§7). The pretrained encoders are listed in §7.

## 3. Environment

- [uv](https://docs.astral.sh/uv/) with Python **3.14** (`.python-version`) and the versions locked in `uv.lock`: `numpy 2.5.3`, `pandas 2.3.3`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `matplotlib 3.11.2`, `pydantic-settings 2.16.3`.
- The submitted configurations use `PAPER_PRIORITY_SEED=42` as the base seed. Every setting can be overridden through the environment or `.env` (`.env.example`).
- Hardware: Apple M1 Pro (10 cores, 32 GB RAM), macOS 27.2, CPU only. A run takes 2–5 minutes, the tests about a minute.
- **Determinism.** The reference machine used two threads for OpenMP, OpenBLAS and Accelerate in AVG5S and Science. Their configurations set these limits. Blend and v4 use the machine defaults. Different numerical libraries or thread counts can reorder near ties.

## 4. Reproduce the three final submissions

All three selected files use seed 42. Run the quick start above from the repository root. The runner starts each pipeline in a separate temporary copy, excludes `reports/` and local settings, and saves each new CSV in `$out`. It prints `KHOP` when the CSV, diagnostic tables, plots and logged summaries match. A `LECH` result triggers a nonzero exit. Compare the CSVs below separately to distinguish a numerical difference in the ranking from a rendering difference in a plot. Omit the three names to include the v4 report baseline.

| Final | Configuration in `configs/` | Kaggle ID | Kept | Public | Private | Expected SHA-256 of the CSV |
|---|---|---:|---:|---:|---:|---|
| AVG5S | [e5-avg5s.env](configs/e5-avg5s.env) | `59823361` | 346 | 0.67189 | 0.64451 | `eaaf1291d0d932b8b16c4434c7aa9d4aeb47fed534bab4deca9ff9885f1f1985` |
| Science | [e5-avg5s-science.env](configs/e5-avg5s-science.env) | `59835117` | 346 | 0.67384 | 0.64747 | `155309ab45f42cda07daf74927df0faf47a521388d8e36a84a869b42bdc7ec6e` |
| Blend | [blend-avg3-pkgv2.env](configs/blend-avg3-pkgv2.env) | `59784272` | 340 | 0.67286 | 0.64143 | `2a7def3d636bdbc31b2dd75cd2040012acbf8552e3c712a474b91a766edce9d6` |

On 19 December 2026 we downloaded the three [selected submissions](https://www.kaggle.com/competitions/assignment-data-mining-261/submissions) again. Each matched the archived CSV and the output reproduced from the frozen caches. To check your own run, use the same shell. A successful `cmp` prints nothing.

```bash
cmp "$out/submission.verify.avg5s.csv" reports/submissions/2026-12-14-avg5s-s42.csv
cmp "$out/submission.verify.science.csv" reports/submissions/2026-12-14-avg5s-science-s42.csv
cmp "$out/submission.verify.blend.csv" reports/submissions/2026-12-13-blend-avg3-pkgv2-s42.csv
```

For a single run with logs, start from a clean environment and leave the cache directory unchanged. Each run replaces `artifacts/submission.csv`.

```bash
name=e5-avg5s  # or e5-avg5s-science, blend-avg3-pkgv2
PYTHONHASHSEED=0 PAPER_PRIORITY_REPORTS_DIR=$(mktemp -d) uv run --env-file "configs/$name.env" paper_priority
shasum -a 256 artifacts/submission.csv
```

**Report baseline.** With all switches off, `uv run paper_priority` runs v4 and regenerates its tracked tables and figures. Use the temporary reports directory shown above for the three final runs. Keep `PAPER_PRIORITY_ARTIFACTS_DIR` at its default so the pipeline can read the committed caches. The original v4 CSV and configuration remain at Git tag `archive/full-experiments`. See REPORT §5.5 for submission history.

**AVG5S and Science.** The stack takes the mean for each of four ordinal probabilities across BGE-small, BGE-base, DeBERTa-v3, SPECTER2 and SciBERT in each repeat. The pipeline checks IDs and held-out folds for all five caches. Both scientific encoders also require a matching training-target hash. The three older member caches predate that field. The five-way mean passes through float32 as in the original run. Science keeps the AVG5S gain for ranking. It selects papers using 50% stack worth, 25% SPECTER2 and 25% SciBERT probability of a label above 1, with a fixed keep fraction of 0.58. The tables and figures cover the shared stack. The log line `Science OOF` scores the new screen (REPORT §5.2.6).

**Blend.** One run builds AVG3 in memory and fits the Package V2 stacking layer on cached predictions from 27 models. It aligns both lists by ID and averages their percentile ranks with equal weights. AVG3 keeps 322 papers and Package V2 keeps 358, so the blend keeps 340. The tables and figures describe AVG3 before this step. Use the log entry `Partner blend OOF [blend]` for the blended score on 200 simulated splits. REPORT §5.2.5 uses 500 paired splits.

**Switches.** All are off by default.

| Variable | Effect |
|---|---|
| `PAPER_PRIORITY_EXTRA_BLOCKS=e5_large_t` | adds a 13-column Level-1 + k-NN block on e5-large title embeddings |
| `PAPER_PRIORITY_FT_BLOCK` | adds four out-of-fold `P(y>k)` columns from the stored AVG3 mean (`ft_avg3`) or the five member caches (`ft_avg5s`) |
| `PAPER_PRIORITY_SCIENCE_SCREEN=true` | changes screening for `ft_avg5s` only, incompatible with the Package V2 blend |
| `PAPER_PRIORITY_PARTNER_BLEND=pkg_v2` | enables the rank blend using the cached predictions in `artifacts/pkg_v2_preds.npz` |
| `PAPER_PRIORITY_ANALYSIS=1` | adds the nested cutoff check, the group ablation and the out-of-fold tables; the submission is unchanged (about 20 min) |

**Checking AVG3.** To rebuild the average without training, copy the three seed-42 caches to a temporary folder. The script checks IDs, folds and any available training-target hashes before averaging each of the four probabilities.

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

Other model keys are `bge_base`, `specter2` and `scibert`. For DeBERTa use `--model deberta_v3_base` and add `--with sentencepiece --with protobuf` before `python`.

## 5. Validation and expected results

- **Protocol.** 3×5 repeated stratified cross-validation (by `venue + Label`, seed 42) over the 2,494 training papers. Papers with `id < 713` never appear in the test range; they are trained with weight 0.7 and not scored. The primary scoring pool contains 1,781 papers with `id >= 713`. Package V2 uses its own five folds grouped by normalized title. Its cached predictions are aligned by ID before scoring on the same pool.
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

The three seed-42 runs also report scores on the same 1,781 labelled papers. In the single-run logs (§4) check `Full Val Score` for AVG5S, `Science OOF` for Science and `Partner blend OOF [blend]` for Blend. The last two apply the final selection step **after** the base model's diagnostics.

| Final method | Full pool score | Relevance Q | Coverage R | 200 simulated splits |
|---|---:|---:|---:|---:|
| AVG5S | 0.6196 | 0.5104 | 0.7883 | 0.6349 ± 0.0205 |
| Science | 0.6164 | 0.5088 | 0.7817 | 0.6317 ± 0.0204 |
| Blend | 0.6185 | 0.5211 | 0.7609 | 0.6331 ± 0.0206 |

The following estimates use **500 paired draws** of 298 papers after applying each method to the full validation pool. They describe individual methods. REPORT §5.2.6 compares sets of three on batches of 596 papers. The Package V2 branch uses fixed pool priorities, while the other branches of the selected trio apply their cutoffs within each batch.

| Final method | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---:|---:|---:|---:|
| AVG5S | 0.635083 | 0.633150 | 0.632680 | 0.633638 |
| Science | 0.632015 | 0.631793 | 0.629463 | 0.631090 |
| Blend | 0.633399 | 0.632184 | 0.632002 | 0.632528 |

Only seed 42 is packaged. Seeds 43 and 44 check sensitivity to the fold split. The pipeline log uses 200 draws.

To regenerate the v4 analysis tables of REPORT §5 (`PYTHONHASHSEED=0` removes differences of about `1e-9` between runs):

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
| `pseudo_test.py` | v4 on a hidden quarter of the pool (§5.2.4 of REPORT) |
| `outer_validation.py` | historical 596-paper holdout for a single block with holdout-specific caches (REPORT Appendices C–D) |
| `build_ft_title_oof.py`, `check_ft_title_oof.py`, `average_ft_caches.py` | fine-tuned-encoder caches, their label-leak check, and their mean |
| `build_partner_cache.py` | turns the predictions of `package_v2/` into `artifacts/pkg_v2_preds.npz` |
| `package_v2/train_all.sh` | trains the 27 models of Package V2 from the raw data (§7) |
| `check_structure.py` | repository structure rules |

The earlier selection scripts (`compare_runs.py`, `early_rows_check.py`, `final_set_sim.py`, `compare_holdout_sets.py`) are archived at commit `b9946fc`. The later paired comparisons in REPORT §5.2.6 were run separately.

Run `uv run pytest` for the tests, including the three CSV checksums and a full run on synthetic data. The [development guide](docs/dev-guide.md) lists all checks and the command to reproduce v4 and the three submissions against their stored references.

## 7. External resources (Rules §7)

| Pretrained encoder | Licence | Used in |
|---|---|---|
| [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) | Apache-2.0, MIT | all files, frozen (`artifacts/title_embeddings_cache.npz`) |
| [`intfloat/e5-large-v2`](https://huggingface.co/intfloat/e5-large-v2) | MIT | the final set, frozen (`artifacts/title_emb_e5_large_t.npz`) |
| `BAAI/bge-small-en-v1.5` | MIT | AVG3 and AVG5S, fine-tuned inside each fold |
| [`BAAI/bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5), [`microsoft/deberta-v3-base`](https://huggingface.co/microsoft/deberta-v3-base) | MIT | AVG3 and AVG5S, fine-tuned inside each fold |
| [`allenai/specter2_base`](https://huggingface.co/allenai/specter2_base) (Apache-2.0), [`allenai/scibert_scivocab_uncased`](https://huggingface.co/allenai/scibert_scivocab_uncased) (none on the model card; code repository Apache-2.0), `BAAI/bge-large-en-v1.5`, `intfloat/e5-large-v2`, [`WhereIsAI/UAE-Large-V1`](https://huggingface.co/WhereIsAI/UAE-Large-V1) (MIT) | see left | All five in Package V2. AVG5S and Science also use SPECTER2 and SciBERT fine-tuned separately on titles. |

**External metadata.** Among the selected files only Blend uses external metadata. It uses abstracts, topics, keywords and authors from OpenAlex and Crossref, matched by DOI or title (REPORT §6.5). The committed `artifacts/pkg_v2_preds.npz` is enough to rebuild the submission. To rebuild that cache from the raw data, choose a new artifacts folder so that the committed cache is not touched:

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
3. **Shared dependency.** All three final files use fine-tuned encoders whose caches cannot be rebuilt bit for bit, and all share the three encoders of AVG3. AVG5S and Science also share the exact gain predictions. Each fine-tuned title encoder averages 25 models per test row and 5 per out-of-fold row in each repeat.
4. **Missing caches.** Without its cache the base or e5-large block falls back to zeros with a warning (`set to 0` in the log) and the file changes; the fine-tuned block stops with an error instead.
5. **Base embedding cache.** It was built by an earlier encoder whose tokenizer is not in the repository; recomputing it changes 69 of 3,090 titles and swaps 4 papers in v4, so keep the committed cache.
6. **Export details.** Priorities tied after rounding are separated by array position, and the keep quantile is taken before front-matter papers are removed. Both are part of the submitted files.
