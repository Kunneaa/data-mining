# CO3029 Assignment Data Mining - 261: Personalized Paper Reading Prioritization

Reproducible Data Mining pipeline for the private Kaggle competition **Assignment Data Mining - 261** (*"Recommend what to read next: prioritize relevant papers while providing broad coverage of the papers"*). The full technical report is [`REPORT.md`](REPORT.md).

## Reproduction checklist (course Rules §5)

| Item | Where |
|---|---|
| Input data | The three Kaggle files in `data/raw/`, with their `sha256` (§3) |
| Environment | `uv sync`: Python 3.14 and the versions locked in `uv.lock` (§4) |
| Command | `uv run paper_priority` from the repository root writes `artifacts/submission.csv` (§5) |
| Submitted files | Exact CSVs in `reports/submissions/`, one named configuration per file in `configs/`, expected `sha256` per file (§5) |
| Local validation | Protocol and expected scores (§6) |
| Hardware and run time | Apple M1 Pro, 10 cores, 32 GB RAM; about 2 min per run, 2–5 min with extra blocks (§4) |
| Tests and checks | `uv run pytest` and the structure checks (§8) |

```bash
uv sync
# put train.csv, Test.csv and Submission.csv from the competition Data tab into data/raw/
uv run paper_priority
shasum -a 256 artifacts/submission.csv   # 83492dcd… (default pipeline, §5)
```

---

## 1. Task and metric

Each of the 596 test papers (metadata: `id`, `title`, `venue`, `year`, `authors`, `doi`) receives a finite, non-negative `priority`: `0` excludes the paper; the others are recommended in descending order of priority, ties broken by ascending `str(id)`.

On each hidden split (Public 298 / Private 298), for recommended papers at positions $r = 1..m$ with hidden ratings $y_r \in \{1..5\}$:

$$g_r = \frac{y_r - 1}{4}, \quad w_r = \frac{1}{\log_2(r+1)}, \quad Q = \frac{\sum_r w_r g_r}{\sum_r w_r}, \quad R = \frac{\#\{\text{recommended}, y > 1\}}{\#\{y > 1 \text{ in split}\}}, \quad \text{Score} = \frac{2QR}{Q+R}.$$

The formula of the competition **Evaluation** page is implemented exactly (`modules/evaluation/metric.py`, tested in `tests/evaluation/`). The Overview page mentions "coverage measured through title similarity"; the Evaluation page states that it is *not* part of the metric, and the Evaluation specification is followed.

**Why exclusion matters.** A recommended rating-1 paper adds weight to the denominator of $Q$ but no gain: on the target pool `train[id >= 713]` (1,781 papers) a perfect ranking that recommends everything scores `0.5498`, and `0.7363` when the rating-1 papers are excluded. The pipeline therefore estimates the expected gain $\hat g$ (ordering) and $P(y > 1)$ (exclusion) separately, and calibrates the cutoff on the metric itself.

## 2. Repository layout

```
src/paper_priority/
  app/main.py                 # entry point: `uv run paper_priority`
  modules/datasets/           # raw loading, incl. the broken-quote Test.csv parser
  modules/preprocessing/      # metadata cleaning, train + test frame
  modules/featurize/          # TF-IDF/SVD/clusters, title embeddings (cached), fold features, static features;
                              # Apriori 1–3-itemsets and title-only topic clusters for the descriptive tables
  modules/modeling/           # Level-1 block: ordinal LogisticRegression + Ridge
  modules/evaluation/         # official metric, 298-paper split simulation, cutoff selection, nested checks, corrected t-test
  modules/reporting/          # rule and cluster tables, report figures
  modules/training/           # 3x5 repeated CV stacking, Level-2 learners, extra embedding blocks, optional fine-tuned-encoder block,
                              # group ablation, submission
  shared/                     # settings (.env), logging
configs/                      # one *.env per submitted file (named run configurations)
scripts/                      # report tables, pseudo-test, diagnostics, cache builders, check_structure.py
data/raw/                     # Kaggle files (not in git)
artifacts/                    # submission.csv (generated) + committed embedding caches and the fine-tuned-block cache;
                              # artifacts/external/: DOI-metadata caches
reports/tables/ reports/figures/   # tables and figures used by REPORT.md
reports/submissions/          # exact CSV files submitted to Kaggle
docs/                         # dev-guide.md (repository rules), public-observations.md (Public-only uploads)
tests/                        # pytest, one folder per module
```

## 3. Input data

| File | Source | Place at |
|---|---|---|
| `train.csv` (2,494 labelled papers) | competition **Data** tab | `data/raw/train.csv` |
| `Test.csv` (596 papers) | competition **Data** tab | `data/raw/Test.csv` |
| `Submission.csv` (sample, 596 ids, priority 0) | competition **Data** tab | `data/raw/Submission.csv` |

- Data licence: CC BY-NC-SA 4.0 (competition page). The competition is private, so the files are not redistributed here.
- `sha256` of the files behind every number and submission in this repository (`shasum -a 256 data/raw/*.csv`): `train.csv` `d591c126e1a7554895a72749f04ea95be199526d1b05ebe42803783d8be4822a`, `Test.csv` `61d655b2512d8bd27ec593e8a149e172e0e3283e618e1ea0b5840e5f717399d6`, `Submission.csv` `28bd7d7fc802301f599d3b4066379f1ba3d4f97b2089b2f9bbac2fe63fc4fae6`.
- `Test.csv` does not quote fields that contain commas (34 titles, most multi-author rows), so `pd.read_csv` fails; `parse_broken_test_csv` re-anchors every row on the venue token and rebuilds all 596 rows.
- Only the `id` order of `Submission.csv` is used. Our copy was re-created from the `Test.csv` id order (CRLF, 4,703 bytes) because an early version of the pipeline overwrote it; the official download works as well.
- The default pipeline uses no external data. `e5ext-keep056` (§5) also uses metadata fetched by DOI for train and test alike (`scripts/fetch_external_metadata.py`, retrieved 2026-11-19); only derived caches are committed (`scripts/build_external_embeddings.py`). Sources: §10.

## 4. Environment

- [uv](https://docs.astral.sh/uv/) with Python **3.14** (`.python-version`, verified on 3.14.7) and the exact versions locked in `uv.lock`: `numpy 2.5.3`, `pandas 2.3.3`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `matplotlib 3.11.2`, `pydantic-settings 2.16.3`.
- Random seed `42` everywhere (`PAPER_PRIORITY_SEED`); every setting can be overridden through the environment or `.env` (`.env.example`).
- Tested on an Apple M1 Pro (10 cores, 32 GB RAM), macOS 27.2. One full 3×5 CV run takes about 2 min for the default pipeline and 2–5 min with extra blocks; `uv run pytest` takes about a minute.
- **Determinism.** With the default thread settings, every file of §5 is reproduced bit for bit on this machine, also from a clean clone. With one BLAS/OpenMP thread (`OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1`) the default file is still identical, but the files with the 1024-dimensional e5-large block are not: the same papers are kept and only a few near-tied ones change order (Spearman `≥ 0.9999`, at most 5 positions, scores within `0.0006`, nested estimate within `0.0021`). The unrounded predictions also differ by about `1e-9` from run to run, because Python iterates over the author sets in a different order in every process; with `PYTHONHASHSEED=0` two runs are bit-identical. The submissions and the rounded tables are unaffected, except two rows of the analysis tables (§6). Once, with six pipelines running at once, a non-submitted seed-43 variant also changed slightly. The fine-tuned-encoder block of `configs/e5-bgeft.env` (§6) is read from a committed cache, so that configuration is as reproducible as the other e5-large files; rebuilding the cache itself is not bit-reproducible (GPU fine-tuning) and gives a slightly different file. One Docker Linux/arm64 replay of F (Python 3.14.7, committed caches and hash seed 0) kept 346 papers, with 345 in common and a maximum rank shift of 5 among those papers. The byte-identical upload is stored in `reports/submissions/`.

```bash
uv sync
```

## 5. Reproduce the submission

```bash
uv run paper_priority          # run from the repository root
```

Outputs:
- `artifacts/submission.csv` — 596 rows; 334 recommended with unique priorities in `[1, 10]`, 262 set to 0 (incl. all 15 proceedings/front-matter records). Check it with `shasum -a 256 artifacts/submission.csv`.
- `reports/tables/{validation_summary,association_rules,cluster_profiles,error_analysis}.csv` and `reports/figures/fig1..fig4*.png`.
- The run summary (nested score, calibrated cutoff, ablation table) goes to the log (stderr).
- Separately, `uv run python scripts/build_dm_tables.py` (about 10 s) writes `reports/tables/itemset_rules.csv`, `reports/tables/topic_cluster_profiles.csv` and `reports/figures/fig5_topics_and_itemsets.png` for REPORT §4.1–4.2; it does not touch the submission.

The eight frozen submissions below are stored unchanged in `reports/submissions/` and have named configurations in `configs/`. The third file of the final set, the mean of three fine-tuned encoders (AVG3, Kaggle `59323710`, campaign of 2026-12-03 below), was added on 2026-12-07 together with its caches `artifacts/title_ft_{bge_base_ft,deberta_v3_base_ft,ft_avg3}_s42.npz`; `ft_avg3` is the mean of the committed BGE-small cache and the other two, and `scripts/average_ft_caches.py` rebuilds it with identical ids, folds and predictions.

| File in `reports/submissions/` | `configs/<name>.env` | Kaggle submission | Public | Expected `sha256` of `artifacts/submission.csv` |
|---|---|---|---|---|
| `2026-11-18-v4-keep056.csv` | `v4` (all defaults) | `58539814`, uploaded 2026-11-19, in the final set until the cutoff hedge of F replaced it on 2026-11-25 (REPORT §5.2.2) | 0.65318 | `83492dcdb23729b5271d4e8e6dcd1954fe311110521143a6cdd04a414490e558` |
| `2026-11-19-e5ext-keep056.csv` | `e5ext-keep056` | `58546335`, uploaded 2026-11-19, in the final set until the mean of three fine-tuned encoders replaced it on 2026-12-04 (REPORT §5.2.2) | 0.66229 | `64a439d1a96da5de540e817a1b4e0bc6a0ebfda8304abb889e2483b5546eafd5` |
| `2026-11-25-e5-bgeft-keep058.csv` (F) | `e5-bgeft` | `58870182`, uploaded 2026-11-25, **final set** | **0.66474** | `320979c8f5ad64d2410102ebf994d9b13d30debac4526d17fc271eb3bc02b8ff` |
| `2026-11-25-e5-bgeft-keep064.csv` (F, `keep = 0.64`) | `e5-bgeft-keep064` | `58878143`, uploaded 2026-11-25, **final set** | **0.66452** | `53092dc4355f68479bd63815225c76dfdee300f4d12222f3da43d9f66557048b` |
| `2026-12-03-f-avg3-s42.csv` (AVG3) | `e5-avg3` | `59323710`, uploaded 2026-12-04, **final set** since 2026-12-04 (REPORT §5.2.2) | **0.66310** | `d1b70e2c9e8fb602008ae47eae4af1a56f618487f106a083df1e77b0d2085c3d` |
| `2026-11-24-e5-qwen4b-tuned-keep056.csv` (T2) | `e5-qwen4b-tuned` | `58827094`, uploaded 2026-11-24, in the final set until F replaced it on 2026-11-25 (REPORT §5.2.2) | 0.65290 | `0c824bddb885eba233d9796d58da0d33610ca3807b4d2d7e0db5f339a638c21e` |
| `2026-11-19-e5large-keep056.csv` | `e5large-keep056` | `58545456`, uploaded 2026-11-19, not selected | 0.66278 | `fa358c3679c6c34014aa96fbf8a53666f784ca08ad996d12b74b580494443dff` |
| `2026-11-20-e5large-keep060.csv` | `e5large-keep060` | `58604346`, uploaded 2026-11-20, in the final set until T2 replaced it on 2026-11-24 (REPORT §5.2.2) | 0.65293 | `4b2bb35a54e885ed4d9871bf361fdfbaccc45ac86d153972f69e856903271c9f` |

To reproduce one of them (every run overwrites `artifacts/submission.csv`):

```bash
PAPER_PRIORITY_REPORTS_DIR=$(mktemp -d) uv run --env-file configs/e5ext-keep056.env paper_priority
```

- The tracked `reports/tables/*` and `reports/figures/*` document the default (v4) pipeline, so the other configurations write their tables to a temporary `PAPER_PRIORITY_REPORTS_DIR` (or run `git restore reports/` afterwards). Do not change `PAPER_PRIORITY_ARTIFACTS_DIR`: the committed embedding caches are read from `artifacts/`.
- Checked from a clean clone of `main` on GitHub (commit `c973df7`) on 2026-11-26: with the three Kaggle files in `data/raw/` and a fresh `uv sync`, the checks of §8 pass and all seven files then present are reproduced byte for byte, both with `PYTHONHASHSEED=0` and with the commands above as written (no fixed hash seed; rerun at `635cf0d`). Rechecked on 2026-12-08 from a clean clone at `1e05b47`: the three files of the final set (`e5-bgeft`, `e5-bgeft-keep064`, `e5-avg3`) are reproduced byte for byte with the commands above; on the same day the golden check of all eight named configurations (`tests/golden/run_goldens.sh`, sha256 of each file and its run summary) matched as well. The two F files read the committed cache of the fine-tuned block, which cannot itself be rebuilt bit for bit (§6).
- Earlier Kaggle submissions (2026-11-18: `Submission.csv` 0.61467, `Submission.csv` 0.60279, `submission_keep100_nofm.csv` 0.60002 Public) came from code versions that are no longer in the repository and are not selected. The Public score (298 papers) is feedback only: no model, feature or cutoff was tuned on it, and every final set was fixed before its new files were scored. One aggregate Public signal did shape the set: v4's Public score lay `+1.7` std above the 298-split simulation, which prompted the `65%`-worthwhile robustness scenario and the `keep = 0.64` hedge (REPORT §3 Insight 5, §5.2.2).

**Public-observation uploads (2026-11-29 to 2026-12-08).** After the final set was chosen, the remaining daily quota was used for files that failed the acceptance rule or were never screened, uploaded in an order fixed before any of their scores was seen. Their Kaggle IDs, Public scores and SHA-256 are listed in [`docs/public-observations.md`](docs/public-observations.md); Public scores did not change the final selection. The detached runner was stopped on 2026-12-08 at the owner's request; the files still queued then were not uploaded.

**AVG3 in the final set.** Of the Public-observation files only AVG3, the mean of three fine-tuned encoders, is selected for Private. It failed the pool screen but passed a rule registered before its run on a reserve cohort of 596 pool papers never used as a holdout (their labels did enter the pool screens, so this is not an independent replication; REPORT §5.2.2), and on 2026-12-04 it replaced the e5 + external file `58546335`; its Public score arrived after the decision and was not used. The rule compared procedures recalibrated on the cohort (AVG3 there: `beta = 0.25`, `keep = 0.56`), not the submitted file. AVG3 is F with the fine-tuned block replaced by the mean of `P(y > k)` from the BGE-small, `bge-base` and DeBERTa-v3 caches (`scripts/average_ft_caches.py`; `PAPER_PRIORITY_FT_BLOCK=ft_avg3`, calibrated `beta = 0`, `keep = 0.54`, 322 recommended). The source caches were built outside the project environment with `scripts/build_ft_title_oof.py --model bge_small|bge_base|deberta_v3_base`, and a rebuilt cache is not bit-identical (GPU fine-tuning); the file and the three caches have been committed since 2026-12-07, and the file is rebuilt from them byte for byte.

## 6. Local validation (expected results)

### 6.1 Protocol and expected scores

- **Protocol:** 3×5 repeated stratified CV (stratified by `venue + Label`, seed 42) over all 2,494 training papers; papers with `id < 713` (all ICLP + the most recent KR papers, absent from the test set) are trained with weight 0.7. The primary metrics are computed on the 1,781 target-pool papers `id >= 713`, which match the test distribution.
- **Cutoff calibration:** grid over `beta ∈ {0, 0.25, 0.5}` (mix of $\hat g$ and $P(y>1)$ used for exclusion) and `keep ∈ {0.50..0.64}`, maximising the mean score over 200 simulated 298-paper splits. Result: `beta = 0.5`, `keep = 0.56`.
- **Nested threshold check:** the same cutoff search inside 5 outer folds gives `0.6032 (Q = 0.5164, R = 0.7250)`. Nesting covers the cutoff. In historical CV, Level-2 refits use meta-features from other folds whose Level-1 fits saw the evaluated fold's labels. The pool was also used during development. Treat these estimates as screening results (REPORT §5.1).

| Stage | Val score | Q | R | 298-split sim (mean ± std) | AUC(y>1) |
|---|---:|---:|---:|---:|---:|
| Recommend all, unranked | 0.4917 | 0.3260 | 1.0000 | 0.4948 ± 0.0224 | 0.5000 |
| Clustering only | 0.4982 | 0.4176 | 0.6172 | 0.5082 ± 0.0236 | 0.5954 |
| Association rules only | 0.5594 | 0.4674 | 0.6966 | 0.5732 ± 0.0206 | 0.7343 |
| TF-IDF only | 0.5830 | 0.4888 | 0.7221 | 0.5973 ± 0.0210 | 0.7584 |
| Embeddings only | 0.5849 | 0.4978 | 0.7089 | 0.5977 ± 0.0213 | 0.7599 |
| Level-1 joint | 0.5968 | 0.5022 | 0.7353 | 0.6102 ± 0.0211 | 0.7791 |
| Meta HistGBDT | 0.6013 | 0.5055 | 0.7420 | 0.6149 ± 0.0206 | 0.8016 |
| Meta XGBoost | 0.6048 | 0.5086 | 0.7457 | 0.6181 ± 0.0211 | 0.8018 |
| Meta linear stacker | 0.6029 | 0.5068 | 0.7439 | 0.6167 ± 0.0210 | 0.8016 |
| Final ensemble, no cutoff | 0.5324 | 0.3628 | 1.0000 | 0.5563 ± 0.0193 | 0.8039 |
| **Final ensemble, calibrated** | **0.6046** | 0.5084 | 0.7457 | **0.6186 ± 0.0209** | **0.8039** |

All ablation stages reuse the cutoff calibrated for the final ensemble.

### 6.2 Switches and the submitted configurations

All are off in the default pipeline; `configs/*.env` holds the combination of each submitted file.

| Variable | Effect | Used by |
|---|---|---|
| `PAPER_PRIORITY_EXTRA_BLOCKS=<key>[,<key>]` | adds one Level-1 + k-NN block (13 meta-features) per embedding source of `featurize/extra_embeddings.py`: `e5_large_t` (`intfloat/e5-large-v2` on titles), `abstract_bge_small`, `tldr_bge_small`, `s2_specter2` (DOI metadata), `qwen3e_4b_t` | every file except v4 |
| `PAPER_PRIORITY_TUNE_EXTRA_BLOCKS=true` | chooses `C` and the Ridge `alpha` of every extra block by CV inside each fold's training rows | T2 |
| `PAPER_PRIORITY_FT_BLOCK=<key>` | adds 4 meta-features `P(y>k)` predicted by a title encoder fine-tuned inside each CV fold, read from `artifacts/title_ft_<key>_s<seed>.npz` (built outside the project environment, §6.3); the run stops if that cache is missing or was built for other folds | F (`e5-bgeft`) |
| `PAPER_PRIORITY_KEEP=<ratio>` | fixes the share of recommended papers and keeps the calibrated `beta` (REPORT §5.2.2) | `e5large-keep060`, `e5-bgeft-keep064` |
| `PAPER_PRIORITY_SELECT=ems` | the number of recommended papers is the size that maximises the batch's plug-in expected metric instead of a fixed share; cannot be combined with `PAPER_PRIORITY_KEEP`; rejected at all three seeds (REPORT §5.2.1, R55), so no submitted file uses it | — |
| `PAPER_PRIORITY_ANALYSIS=1` | evaluation analysis (§6.4); the submission is unchanged | — |
| `PAPER_PRIORITY_COMPARE_ONLY=1` | with analysis on, writes full-model OOF and fold scores without refitting every leave-one-group-out variant | — |

At seeds 42/43/44, AUC(y>1) and the 298-split simulation are:

| Configuration | AUC(y>1) | 298-split simulation | Acceptance rule (REPORT §5.2) |
|---|---|---|---|
| v4 | `0.8039 / 0.8035 / 0.7982` | `0.6186 / 0.6175 / 0.6173` | — |
| T2 | `0.8178 / 0.8156 / 0.8117` | `0.6282 / 0.6230 / 0.6236` | met in every seed; confirmed once on the unused seeds 45–47 |
| `e5large-keep056` | `0.8122 / 0.8112 / 0.8070` | `0.6230 / 0.6193 / 0.6197` | reference for `e5-bgeft` |
| `e5-bgeft` | `0.8303 / 0.8305 / 0.8260` | `0.6287 / 0.6284 / 0.6276` | met against `e5large-keep056`; confirmed once on the unused seeds 48–50 (`AUC(y>1)` `+0.018 … +0.020`, split simulation `+0.009 … +0.010`, corrected `p ≤ 0.0003`) |

New seeds re-split the same papers, so neither confirmation rules out a gain that is specific to this pool; on the 713 training papers outside the primary scoring pool, the e5-large and fine-tuned blocks keep a gain and T2 does not (`scripts/early_rows_check.py`, REPORT §5.2.1–5.2.2). All measured extensions, accepted or rejected, are in REPORT §5.2 and Appendix A.

### 6.3 Embedding and fine-tuned caches

**Precomputed title embeddings.** Qwen3-Embedding needs PyTorch, which is not a project dependency: the cache is built once outside the project environment and the pipeline only reads it (a missing or misaligned cache sets the block to 0 with a warning). The committed `artifacts/title_emb_qwen3e_4b_t.npz` comes from [`Qwen/Qwen3-Embedding-4B`](https://huggingface.co/Qwen/Qwen3-Embedding-4B) with a topic instruction (about 8 GB to download, built in float16):

```bash
PAPER_PRIORITY_ARTIFACTS_DIR=$(mktemp -d) uv run --with torch --with sentence-transformers python scripts/build_st_title_embeddings.py --model Qwen/Qwen3-Embedding-4B --key qwen3e_4b_t --dtype float16 --revision 5cf2132abc99cad020ac570b19d031efec650f2b
```

**Fine-tuned title encoder (`configs/e5-bgeft.env`).** `scripts/build_ft_title_oof.py` rebuilds the 3×5 folds of the pipeline and, inside every fold, fine-tunes [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) on the titles and labels of the fold's training rows only: five models per fold, each trained on four fifths of those rows and stopped early on the remaining fifth, are averaged to predict `P(y>k)`, `k = 1..4`, for the fold's evaluation rows and for the test rows.

- The cache stores the fold that held out every training row, and the pipeline stops if it was built for other folds, which blocks reuse with a different fold assignment; `scripts/check_ft_title_oof.py` (about 1 min on the CPU, same temporary environment) shows that the predictions of evaluation rows do not change when their labels are flipped.
- PyTorch is not a project dependency: the cache is built outside the project environment, once per seed (about 80 min for three seeds in parallel on the M1 Pro GPU), and the script refuses to overwrite an existing cache.
- Fine-tuning on the GPU is not bit-reproducible, so the committed `artifacts/title_ft_bge_small_ft_s42.npz` is the reference for this configuration: with it, `uv run --env-file configs/e5-bgeft.env paper_priority` writes an `artifacts/submission.csv` with `sha256 320979c8f5ad64d2410102ebf994d9b13d30debac4526d17fc271eb3bc02b8ff` (346 recommended, `beta = 0`, `keep = 0.58`; uploaded on 2026-11-25 as `58870182`, §5).

Any other seed needs its own cache first:

```bash
PAPER_PRIORITY_SEED=43 uv run --with torch --with sentence-transformers python scripts/build_ft_title_oof.py
```

The launch scripts kept from the runs of 2026-12-02 to 2026-12-04 pin `torch==2.15.0`, `transformers==5.25.0` and `sentence-transformers==6.3.0`; add those pins to the command above to stay close to them. The versions behind the committed caches of 2026-11-25 (BGE-small) and 2026-12-03 (`bge-base`, DeBERTa-v3) were not recorded. Each of the three source caches stores its checkpoint revision and training parameters (`model`, `revision`, `params` in the `.npz`).

The historical branches for F2, F3, P and V1–V4 were removed in the 2026-11-28 repository squash. REPORT §5.2.1 and Appendix A retain their results.

### 6.4 Evaluation analysis (same submission)

`PAPER_PRIORITY_ANALYSIS=1` additionally:

1. nests the full cutoff procedure in 5 folds — `0.6032` (`Q = 0.5114`, `R = 0.7353`), 298-split `0.6166 ± 0.0211` against `0.6186` in-sample;
2. refits Level-2 without each feature group on the same 3×5 folds and tests the per-fold differences with the corrected resampled t-test — only the venue/session encodings are significant (`ΔAUC −0.0062`, `p = 0.005` at seed 42);
3. writes `analysis_meta.json`, `oof_pool.csv`, `oof_early.csv`, `ablation_groups.csv` and `ablation_folds.csv` to `reports/tables/` (REPORT §5.1–5.2, Tables A5–A6); `oof_early.csv` holds the out-of-fold predictions of the 713 training papers with `id < 713`, outside the primary scoring pool.

For another seed or configuration add `PAPER_PRIORITY_SEED=<seed>` and a temporary `PAPER_PRIORITY_REPORTS_DIR`; the comparison scripts of §6.5 read such run folders.

```bash
PYTHONHASHSEED=0 PAPER_PRIORITY_ANALYSIS=1 uv run paper_priority   # same artifacts/submission.csv (sha256 83492dcd…), about 20 min
```

```bash
uv run python scripts/subgroup_diagnostics.py     # about 6 s
```

**Hash-seed sensitivity.** `oof_pool.csv`, `ablation_groups.csv` and `ablation_folds.csv` are sensitive to the `1e-9` noise of §4: without a fixed hash seed `oof_pool.csv` differs in its last digits, and two ablation rows can change in the third or fourth decimal (TF-IDF: corrected `p` `0.89` ↔ `0.87`, Priv-298 `0.6183` ↔ `0.6177`; embeddings: `p` `0.230` ↔ `0.228`). The committed tables are the ones quoted in REPORT and agree with a `PYTHONHASHSEED=0` run to `1e-16`, so set that variable when regenerating them; the conclusions hold for either variant.

### 6.5 Scripts and the REPORT sections that use them

Scripts with a command line run as `uv run python scripts/<name>.py`; the cache builders marked "torch" need `uv run --with torch --with sentence-transformers` (§6.3), and `ft_tapt.py` and `ft_references.py` are modules imported by `build_ft_title_oof.py`. Scripts that take options list them with `--help`. The scripts live in `scripts/`; the `.csv` tables named below are written to `reports/tables/`.

| Script | What it does | REPORT sections that use it or its results |
|---|---|---|
| `build_dm_tables.py` | frequent 2–3-itemsets and title-only topic clusters → `itemset_rules.csv`, `topic_cluster_profiles.csv`, `fig5_topics_and_itemsets.png` (§5) | REPORT §4.1–4.2, §5.2.3 |
| `subgroup_diagnostics.py` | from `analysis_meta.json` and `oof_pool.csv`: subgroup, per-rating (`label_levels.csv`), exclusion-oracle (`exclusion_oracle.csv`) and venue tables | REPORT §5.3, Appendix B |
| `compare_runs.py` | compares two analysis runs fold by fold against the acceptance rule (`--tested N` divides the significance level by the number of configurations already measured on the pool, the rule since 2026-11-25; `--descriptive` for historical files) | REPORT §5.2, §6.4, Table A1, Appendix D |
| `public_vs_cv.py` | checks whether the Public differences between submitted files fit a paired simulation on the pool → `public_vs_cv.csv` | REPORT §5.2.2, Appendices D–E |
| `early_rows_check.py` | asks the same question without the leaderboard: `AUC(y>1)` differences between runs on the pool and on the early papers of `oof_early.csv` → `early_rows_check.csv` | REPORT §5.2.2, §6.4, Appendix E |
| `final_set_sim.py` | expected best score of every set of three submissions on a 298-paper half, with an optional fixed `keep` per file → `final_set_sim.csv` | REPORT §5.2.2, Appendix E |
| `pseudo_test.py` | end-to-end pseudo-test on a hidden quarter of the pool (§6.7) | REPORT §5.2.4, Table A4 |
| `outer_validation.py` | outer holdout of 596 pool papers (§6.6) | REPORT §5.1, Appendix C |
| `compare_holdout_sets.py` | compares preselected Private sets on a completed outer holdout (§6.6) | REPORT Appendix E |
| `fetch_external_metadata.py`, `build_external_embeddings.py` | DOI metadata for train and test alike, and the derived committed caches (§3) | REPORT Appendix C |
| `build_st_title_embeddings.py` (torch) | sentence-transformers title-embedding caches (§6.3) | REPORT Table A1, REPORT §6.5 |
| `build_ft_title_oof.py`, `check_ft_title_oof.py` (torch) | fine-tuned-block cache inside every fold, and its label-flip leakage check (§6.3) | REPORT Table A1, Appendix D, REPORT §6.5 |
| `average_ft_caches.py` | AVG3 cache: mean of `P(y>k)` of fine-tuned caches with the same folds (§5) | REPORT §5.2.2, Appendices D–E |
| `ft_tapt.py`, `fetch_dblp_titles.py`, `ft_references.py` | experiments that were not selected, run through `build_ft_title_oof.py`: TAPT/DAPT (`ft_tapt.py`, with the DBLP title corpus of `fetch_dblp_titles.py`) and the R42 references (`ft_references.py`, §6.6) | REPORT Appendix D |
| `check_structure.py` | structure rules that ruff and import-linter do not cover (§8) | — |

### 6.6 Outer holdout and candidate screening

**Outer holdout.** `uv run --env-file configs/e5large-keep056.env python scripts/outer_validation.py --output "$(mktemp -d)"` holds 596 papers from the primary pool out of fitting at both levels and cutoff selection.

- The script uses only `train.csv` to build a temporary cohort and stages the matching embedding caches. Use the same `--split-seed` and `--holdout-ids` file when comparing configurations. Outputs include `holdout_metrics.json` and paired scores for 298-paper draws. `--early-only` holds out all 713 early papers.
- For F, start with `--prepare-only`, build a fresh fold-specific fine-tune cache with `PAPER_PRIORITY_DATA_DIR=<output>/data/raw PAPER_PRIORITY_ARTIFACTS_DIR=<output>/artifacts`, then rerun with the same output directory. K1 uses `--knn-calibrated` in the cache builder and `PAPER_PRIORITY_FT_BLOCK=bge_small_ft_knn` in the pipeline.
- These holdouts use the same dataset considered during development.

**Comparing Private sets.** `uv run python scripts/compare_holdout_sets.py --help` shows how to compare preselected Private sets on a completed outer holdout. The comparison checks the cohort manifest and recomputes each sample's score, quality and recall from the saved priorities and the original labeled `train.csv`. It verifies the source hash and accepts `--source-train` for an archived copy. Run it separately for each holdout cohort.

**Rated-reference encoder (R42, experiment).** Stage the e5-large embedding cache in an isolated artifacts directory, then run the fine-tune cache builder with `--retrieval-conditioned`. Set `PAPER_PRIORITY_FT_BLOCK=bge_small_ft_ref4` and `PAPER_PRIORITY_EXTRA_BLOCKS=e5_large_t` when scoring. Each child model retrieves from its own fit rows. Predictions average the four reference-conditioned probability vectors.

**Candidate screening.** Run the candidate and baseline with `PAPER_PRIORITY_ANALYSIS=1 PAPER_PRIORITY_COMPARE_ONLY=1` into separate report directories at seeds 42, 43 and 44. Pass the three directories per side to `scripts/compare_runs.py --tested N --base ... --cand ...`. It checks the identity and completeness of all paired folds. Use `--descriptive` in place of `--tested N` to inspect historical files.

### 6.7 Pseudo-test (end-to-end estimate, REPORT §5.2.4)

Hide the labels of one quarter of the `id >= 713` pool, run the whole pipeline with that quarter as the test set and score it with the competition metric: `0.6109 ± 0.0104` over 4 quarters × seeds 42/43/44, close to the 298-split simulation. One run (about 2 min; `--fold` 0–3):

```bash
PAPER_PRIORITY_SEED=42 PAPER_PRIORITY_ARTIFACTS_DIR=$(mktemp -d) PAPER_PRIORITY_REPORTS_DIR=$(mktemp -d) uv run python scripts/pseudo_test.py --fold 0 --folds 4
```

## 7. Pipeline overview

| Component | Course technique | In the code (details: REPORT §4) |
|---|---|---|
| Association rules | Itemset-based recommendation | Per fold, Bayesian-smoothed confidences of single-item rules over title 1–2-grams, venue and DOI prefix → 4 features (`featurize/fold_features.py`); descriptive table of 1–2-item rules (`reporting/exports.py`). |
| Frequent 1–3-itemsets | Frequent itemsets, association rules | Apriori (count ≥ 10) and the 2–3-item rules that beat every subset by ≥ 5 points; descriptive (`featurize/itemsets.py`, `scripts/build_dm_tables.py`). |
| Clustering | Clustering | `TruncatedSVD(32)` of the combined TF-IDF → `KMeans(12)`, `KMeans(25)`, `Agglomerative(15)`; fold-wise target encodings of the cluster ids → 6 features (`featurize/representations.py`). |
| Topic clusters | Clustering | Title-only TF-IDF → SVD → `KMeans(12)`, `KMeans(25)`; descriptive (`featurize/topics.py`). |
| Level-1 text models | Classification, regression | Ordinal `LogisticRegression` $P(y>k)$ + `Ridge` on TF-IDF, on title embeddings and on both (`modeling/level1.py`). |
| Level-2 stacking | Classification, regression | 68 meta-features (14 Level-1 OOF, 39 fold features, 7 embedding k-NN, 8 static) → `HistGradientBoosting`, `XGBoost` and a linear stacker; blend 0.10 joint + 0.20 HGB + 0.25 XGB + 0.45 linear (`training/`). |
| Post-processing | — | Front-matter records and everything below the calibrated quantile get `priority = 0`; the kept papers get unique priorities in `[1, 10]` by expected gain. |

**Unsupervised use of test metadata (disclosed per Rules §7):** the TF-IDF vocabularies/IDF, SVD, all clusterings, the author vocabulary and co-author graph, the `(venue, year)` block positions and the title-embedding caches are computed on train + test metadata together; the extra blocks also centre each embedding on the train + test mean (`training/embedding_blocks.py`), and the e5-large, Qwen3 and DOI-metadata caches cover train and test alike. Kaggle test labels are unavailable. In historical CV the separate Level-1 fold fits feed a shared matrix into Level-2, which creates an indirect dependency on the evaluation-fold labels (REPORT §5.1). The optional fine-tuned encoder (§6) is fitted on training titles and labels inside each fold only; test titles are only scored by the fitted encoders.

## 8. Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run lint-imports
uv run python scripts/check_structure.py
```

The last three also run as pre-commit hooks. `uv run pytest` runs 140 tests: the public API of all seven modules, the metric against the Evaluation-page rules (tie-break by `str(id)`, `priority = 0` excluded), the corrected t-test and Apriori counts against hand computations, the cutoff search against an exhaustive grid scan, leakage checks (flipping the labels of the evaluation rows leaves their fold features unchanged; a fine-tuned-block cache built for other folds is rejected), and an end-to-end run of `app.main` on a synthetic 100-paper dataset (no network, no `data/`). The full pipeline on the competition data is checked against the `sha256` values of §5.

## 9. Known issues and limitations

Details and evidence: REPORT §5.3–5.4.

1. **Selection is the bottleneck.** Perfect exclusion with the model's ordering would give ≈ 0.74 on 298-paper splits, perfect ordering with the current exclusion ≈ 0.64 (current ≈ 0.62): improving $P(y > 1)$ (AUC 0.804) matters more than re-ranking.
2. **Train/test feature reference.** Test-row fold features use 100 % of the training set as reference, OOF rows 80 %, so count-type features are slightly larger on test rows; averaging over fold references was tested and changes nothing (REPORT §5.2.4).
3. **Grid edge.** The selected `beta = 0.5` is the largest value searched; a wider grid changes the in-sample score by < 0.001.
4. **Cluster semantics.** Venue and DOI tokens are part of the clustered TF-IDF, so several clusters are venue/publisher groups (NMI with venue 0.654); the title-only topic clusters (NMI 0.109) are descriptive only.
5. **Venue-specific weakness.** `lics` and `cav` (AUC 0.72 and 0.79, against 0.85 and 0.90 for `kr` and `lpnmr`) hold 249 of the 269 worthwhile papers that the cutoff excludes; per-venue cutoffs or models do not help.
6. **Split variance.** Each leaderboard split has 298 papers; simulated std ≈ 0.02.
7. **Embeddings.** Without the committed caches or local HuggingFace snapshots the encoders fall back to zeros, with a warning, and results change (AUC ≈ 0.76). The optional blocks of `PAPER_PRIORITY_EXTRA_BLOCKS` (e5-large, Qwen3, external DOI blocks) behave the same way: a missing or misaligned cache sets the block to 0 with only a warning, so a configuration run without its cache writes a different file; search the log for `set to 0`. The fine-tuned block, by contrast, stops with an error.
8. **Tokenizer and cache provenance.** The committed MiniLM/BGE-small cache was built by an earlier encoder whose tokenizer is not in this repository: eight candidate tokenizers were tried and none reproduces it (the closest, ASCII folding, leaves 38 titles different). Recomputing the cache with the current HF-equivalent tokenizer changes 69 of 3,090 titles (66 with non-ASCII characters), and the default run then differs from the submitted file (4 papers swap in or out of the kept list, calibrated `beta` 0.5 → 0.25, validation `0.6070` vs `0.6046`). A warning is logged when this happens; keep the committed cache for byte-exact reproduction.
9. **Fine-tuned block (opt-in).** Its predictions come from a cache built outside the project environment; a rebuilt cache is not bit-identical (GPU fine-tuning). Test rows average 25 fine-tuned models and out-of-fold rows 5, which the cross-validation cannot see, and the pseudo-test has not been run for this block (it needs the encoder fine-tuned again for every hidden quarter); the Public score of the uploaded file, in line with the pool, is the only end-to-end check of that path. Most of its evidence comes from the same pool as all other numbers; on the 713 never-scored training papers its gain is positive but smaller (REPORT §5.2.1–5.2.2). With AVG3 selected, all three files of the final set depend on this path; AVG3's three source caches are committed but, like F's, cannot be rebuilt bit for bit (§5).
10. **Export details.** Priorities that tie after rounding to `1e-6` are separated by array position rather than by `str(id)`, and the keep quantile is taken before front-matter papers are removed, so slightly fewer papers than `keep` are recommended (2.5% front matter in `Test.csv`); both are part of the submitted files and are kept for byte-exact reproduction.

## 10. External resources

- [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (mean pooling) and [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) (CLS pooling), applied to `"VENUE: title"`; cached in `artifacts/title_embeddings_cache.npz`.
- Extra blocks: [`intfloat/e5-large-v2`](https://huggingface.co/intfloat/e5-large-v2) (every file except v4; MIT) and [`Qwen/Qwen3-Embedding-4B`](https://huggingface.co/Qwen/Qwen3-Embedding-4B) (T2; Apache-2.0). Experiments only (REPORT §5.2.1): [`BAAI/bge-large-en-v1.5`](https://huggingface.co/BAAI/bge-large-en-v1.5), [`thenlper/gte-large`](https://huggingface.co/thenlper/gte-large) (MIT), [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) (Apache-2.0).
- Fine-tuned block (`e5-bgeft`): the same [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT), fine-tuned on training titles and labels inside each CV fold (`scripts/build_ft_title_oof.py`); PyTorch and `transformers` are needed only to rebuild the cache.
- [`BAAI/bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5) (MIT) and [`microsoft/deberta-v3-base`](https://huggingface.co/microsoft/deberta-v3-base) (MIT), fine-tuned with the same recipe (`build_ft_title_oof.py --model bge_base|deberta_v3_base`): averaged with BGE-small in the selected AVG3 file (`59323710`), and alone in Public-observation files (REPORT §5.2.1).
- DOI metadata, used by `e5ext-keep056` (selected until 2026-12-04) and the experiments, retrieved 2026-11-19: [Semantic Scholar Academic Graph API](https://api.semanticscholar.org/api-docs/graph) (abstract, TLDR, fields of study, SPECTER2), [OpenAlex](https://docs.openalex.org) (abstract, topics; CC0), [Crossref REST API](https://api.crossref.org) (abstract).
