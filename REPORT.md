# Technical Report: Personalized Paper Reading Prioritization (`CO3029 Assignment Data Mining - 261`)

[Rules](https://www.kaggle.com/competitions/assignment-data-mining-261/rules) · [Evaluation](https://www.kaggle.com/competitions/assignment-data-mining-261/overview/evaluation) · [Source code](src/paper_priority/) · [Reproduction guide](README.md) · [Final CSVs](reports/submissions/)

## Team and contributions

**Kaggle team** — để em cố nha sếp (`17387203`, previously `Kunne Nguyen`).

The five Kaggle members share project credit equally. The table records assigned responsibilities. The [Kaggle submission record](https://www.kaggle.com/competitions/assignment-data-mining-261/submissions) identifies team leader Bảo as the uploader of all three selected files. Phước contributed Package V2 (§5.2.5).

| Team member | Student ID | Contribution | Assigned responsibilities |
|---|---|---:|---|
| Nguyễn Trần Gia Bảo | `2352103` | 20% | Encoder averaging, Science screening and submission checks. |
| Hồng Chấn Phước | `2352963` | 20% | Package V2, ID alignment and rank blending. |
| Nguyễn Xuân Bách | `2352084` | 20% | Data cleaning, association rules and supporting tables. |
| Đào Văn Thanh Hải | `2352301` | 20% | Clustering, feature construction and figure interpretation. |
| Đặng Thế Lâm Anh | `2352027` | 20% | Validation metrics, error analysis and CSV reproduction checks. |

The team reports that the lecturer approved the exchange of solutions before the Kaggle merger and the combination of the two approaches (§5.2.5).

**GitHub repository** — [https://github.com/Kunneaa/data-mining](https://github.com/Kunneaa/data-mining)

**Final code commit** — [`858ca1834f5d0ba4390223399051a718f3b92eab`](https://github.com/Kunneaa/data-mining/commit/858ca1834f5d0ba4390223399051a718f3b92eab). See README §4 for commands and SHA-256 checksums.

**Final selection on 2026-12-14** — AVG5S (`59823361`), Science (`59835117`) and Blend (`59784272`), all at seed 42. See §5.2.6 for the decision and §5.5 for the files.

**Final result, verified on 19 December 2026.** Science (`59835117`) scored **0.64747** on the [Private leaderboard](https://www.kaggle.com/competitions/assignment-data-mining-261/leaderboard). Kaggle reports **rank 9 of 28 teams** for team `17387203`.

## Executive Summary
A researcher needs a manageable reading list from 596 papers. For each paper we estimate the probability of a rating above 1 and the expected gain. The v4 reference averages both estimates to screen papers, then orders the selected papers by predicted gain. The final methods vary the screening rule or combine two ranked lists (§4.5). On the 1,781 labelled evaluation papers, ranking every paper with our v4 model scores `0.5324`. Filtering the same ranking raises the score to `0.6046`, at the cost of missing 269 worthwhile papers.

AVG5S reduces those misses to 224. Science changes the screening rule while preserving AVG5S order. Blend combines the ranks of the three-encoder model and Package V2. The resulting lists contain 346, 346 and 340 papers. In paired simulations, the selected trio improves the expected best score over the preceding trio by `0.001982` at the observed training mix and `0.002133` under a 65% worthwhile scenario. That difference is small relative to the variation across 298-paper samples. Repeated use of the same labels and indirect dependencies in stacking limit what this comparison can establish (§5).

Science led the three selected files on the 298-paper Private split. It scored 0.00296 above AVG5S and 0.00604 above Blend. AVG5S had led on the local evaluation pool. This reversal matters because the two methods differ only in which papers they retain.

---

## 1. Problem Formulation and Domain Understanding

### 1.1 Stakeholder and Practical Reading Need
We infer an interest in knowledge representation, logic programming and verification from the rated titles and venues. The researcher faces **3,090 candidate papers** from five venues (`ICLP`, `KR`, `LPNMR`, `CAV`, `LICS`) spanning 2016–2026. The recommender must (1) **filter out** irrelevant or non-paper entries (`Label = 1`, *"do not read"*) and (2) **bring high-interest papers forward** (`Label = 2..5`, by increasing preference) to the top of the reading queue.

### 1.2 Inputs, Outputs, and Constraints
- **Inputs:** bibliographic metadata (`id`, `title`, `venue`, `year`, `authors`, `doi`) of 2,494 labeled training papers (`Label` $\in \{1, 2, 3, 4, 5\}$) and 596 unlabeled test papers.
- **Output:** a finite, nonnegative `priority` for every test `id`; `priority == 0` excludes the paper, the others are recommended in descending order, ties broken by ascending `str(id)`.
- **Course constraint:** substantively use at least one Data Mining approach taught in CO3029 (classification, regression, clustering, itemset/association rule mining); we use **all four**.

### 1.3 Mathematical Analysis of the Evaluation Metric
The test set is partitioned into hidden **Public (298 papers)** and **Private (298 papers)** splits. On each split, after excluding `priority == 0` and sorting the recommended papers ($r = 1, \dots, m$) by descending `priority`:

$$g_r = \frac{y_r - 1}{4} \in \{0, 0.25, 0.50, 0.75, 1.0\}, \qquad w_r = \frac{1}{\log_2(r + 1)}$$

$$Q = \frac{\sum_{r=1}^{m} w_r g_r}{\sum_{r=1}^{m} w_r}, \qquad R = \frac{\sum_{r=1}^{m} \mathbb{I}(y_r > 1)}{\sum_{i \in \text{split}} \mathbb{I}(y_i > 1)}, \qquad \text{Score} = \frac{2QR}{Q + R}.$$

We follow the [Evaluation specification](https://www.kaggle.com/competitions/assignment-data-mining-261/overview/evaluation) for scoring. Coverage counts recovered IDs with ratings 2–5. The introductory reference to title similarity does not enter the formula. An empty list, a split with no worthwhile papers or a zero component yields a score of zero. The implementation and tests are in [metric.py](src/paper_priority/modules/evaluation/metric.py) and [tests/evaluation](tests/evaluation/).

**Implications for system design:**
1. **Exclusion pays.** A recommended `Label = 1` paper adds $w_r$ to the denominator of $Q$ and nothing to the numerator. On the target pool `train[id >= 713]` (1,781 papers), a perfect order scores `0.5498` without exclusion and `0.7363` when `Label = 1` papers also get `priority = 0` (`+0.1865`).
2. **$Q$ and $R$ trade off**, so we estimate the expected gain $\hat{g}_i$ (for ordering) and the worthwhile probability $\hat{w}_i = P(Y > 1 \mid x_i)$ (for exclusion) separately, and calibrate the cutoff directly on $\frac{2QR}{Q + R}$.
3. **No ties:** exact ties fall back to string-sorted `id` order, so kept papers get unique continuous priorities in `[1.000000, 10.000000]`.

---

## 2. Data Analysis and Cleaning

### 2.1 Dataset Integrity and Cleaning Findings

| Issue | Evidence | Handling |
| :--- | :--- | :--- |
| Broken quoting in `Test.csv` | `pd.read_csv` fails: 34 titles and the multi-author lists contain unquoted commas (6 to 16 raw fields per line) | `parse_broken_test_csv` anchors each row on `id`, `doi` and the venue token followed by `year`; IDs match `Submission.csv` (`596/596`). The corrected `Test_fixed.csv` (on Kaggle since 2026-12-04) gives identical features |
| Missing values, HTML | 192 of 2,494 training rows (`7.7%`) lack authors; 42 training and 15 test titles contain HTML entities | `has_no_author` flag (Insight 3); `html.unescape` + whitespace normalization |
| Reused DOIs and URLs | 13 DOIs occur more than once; one CEUR URL is attached to 27 distinct papers (25 train, 2 test); two Semantic Scholar URLs link train/test pairs | The main stack uses prefix, subvenue and volume/chapter features. Paper IDs remain the row keys. Package V2 also uses DOIs to look up metadata (§6.5). |
| Repeated titles | 5 exact title groups after cleaning (14 rows). A lowercase key with runs outside `[a-z0-9]` collapsed to a space gives 6 groups (16 rows), two with conflicting ratings. No normalized title spans train and test. | Keep all rows. A title match alone cannot establish identical papers or bound annotation noise. We check the fold impact in §5.1. |
| Author name variants | 126 names differ only in letter case, 49 only by accents, 8 by hyphens or dots | lower-casing and the `A_norm` keys merge all but the accent variants; folding accents would add a training co-author to only 2 test papers |
| Merged venues | `cav` holds 52 papers of the IEEE *Connected and Automated Vehicles Symposium* and 27 workshop papers; `kr` 20 papers with Springer DOIs; `lics` 15 later journal versions | `venue` kept as given; DOI-derived `subvenue` and `doi_prefix` features added (Insight 2) |

**Title length.** The median cleaned title contains eight whitespace-separated words in both sets. The middle half spans six to ten words in each. Word n-grams capture short phrases, while character n-grams retain fragments of rare terms (§4.2).

**Label imbalance and venue skew (Figure 1A).** The 2,494 training labels are `1`: `36.2%`, `2`: `20.6%`, `3`: `17.6%`, `4`: `14.7%`, `5`: `10.9%`. `lpnmr` (`18.1%` Label 1) and `iclp` (`25.7%`) are favored, whereas `cav` (`45.7%`) and `lics` (`47.7%`) are nearly half "do not read".

![Label Distribution and Domain Shift](reports/figures/fig1_label_venue_distribution.png)

*Figure 1 — (A) label mix per venue in the training set; (B) label mix of `id < 713` (training only) versus `id >= 713`, the population the test set is drawn from (Insight 1).*

---

## 3. Insights from Domain and Data Analysis

1. **Insight 1 — Sampling shift (Figure 1B).** IDs group papers into venue and year blocks. The 713 papers with `id < 713` (all `iclp` and the most recent `kr` papers) are all in `train.csv` (`25.2%` `Label = 1`); every test paper lies in `id >= 713`, where the **labelled** share with `Label = 1` rises to **`40.6%`** (worthwhile rate `59.4%`). We train on `id < 713` with weight `0.7` (`+0.0048` CV over weight `0.0`) but score and calibrate only on `id >= 713`.
2. **Insight 2 — Sub-venues inside `doi`.** In `cav`, the IEEE CAVS papers (42 train / 10 test) have mean `Label = 3.048`, against `2.034` for `cav_springer` and `1.111` for `cav_ceur`.
3. **Insight 3 — Co-authors.** After name normalization (`A_norm`), **`434 / 596` (`72.8%`)** test papers share an author with `train.csv` (`413` by exact match); papers without authors (`6.96%` of `train[id >= 713]`, `6.88%` of `Test.csv`) are worthwhile only `42.7%` of the time.
4. **Insight 4 — Sessions and front matter.** Neighbouring IDs within a `(venue, year)` block mirror conference sessions (lag-1 `Label` autocorrelation **`0.2308`**); front-matter records, detected from the title (`is_frontmatter`), are **`74 / 74` `Label = 1`** in `train.csv`, and `Test.csv` has 15.
5. **Insight 5 — Visible sampling pattern.** Test papers account for 596 of 2,377 rows in the eligible ID range. The fraction varies from 23.6% to 27.2% across venues. The lag-1 autocorrelation of the test indicator is 0.0308. These observations motivate interleaved validation folds. They cannot establish random sampling or reveal the hidden label mix. We use the observed 1,058 / 1,781 worthwhile rate (59.4%) as a working assumption and test a higher rate of 65% (§5.2.6).

**From observations to design decisions.** The table separates what we measured from what we had to assume (the test labels are hidden), and points to where each decision is tested.

| # | Observation (measured) | Assumption it relies on | Design decision | Tested in |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `id < 713` is train-only and has fewer `Label = 1` papers (`25.2%` vs `40.6%`) | test papers come from the same population as `train[id >= 713]` | score and calibrate only on `id >= 713`; train on `id < 713` with weight `0.7` | Insight 1 (`+0.0048` over weight 0) |
| 2 | the visible test share is close to 25% across venues | a random half of a similar population is a useful proxy | random stratified CV; 298-paper split simulation as the Private estimate | §5.1, §5.2.2 (cutoff under `65%` worthwhile), §5.2.4 (pseudo-test `0.6109` vs simulation `0.6186`) |
| 3 | venue, sub-venue and DOI prefix move the `Label = 1` rate from `18%` (`lpnmr`) to `48%` (`lics`) | venue is a prior; title words decide within a venue | venue / sub-venue / DOI-volume encodings; venue and DOI items in the transactions | §5.2 ablation, Figure 5 |
| 4 | neighbouring ids share labels (lag-1 autocorrelation `0.23`); front matter is `74/74` `Label = 1` | ids follow conference sessions | session smoothing features; rule-based exclusion of front matter | §4.3, §5.3 |
| 5 | `72.8%` of test papers share an author with train (after name normalization); papers without authors are worthwhile only `42.7%` of the time | the researcher follows people as well as topics | co-author propagation features; `has_no_author` flag | §5.2 ablation |
| 6 | with true labels and a perfect order, excluding the `Label = 1` papers lifts the score from `0.550` to `0.736` (§1.3) | our `P(Y > 1)` is accurate enough to exclude by a threshold | separate exclusion score $\hat w$ and ordering score $\hat g$; cutoff calibrated on the metric | §4.4, Figure 2 (`+0.062` on 298-paper splits) |
| 7 | titles predict the label far better than abstracts (block AUC `0.78` vs `0.66`) | the researcher judged papers mainly by title and venue | title-based encoders; no paper content in v4, AVG5S and Science (the blend uses abstracts through Package V2, §5.2.5) | §5.2.1 |

---

## 4. Solution Design and Implementation

All three submissions extend v4, the default pipeline in `src/paper_priority/`. Sections 4.1–4.4 describe its four course methods and the reference cutoff. Section 4.5 traces each final file from the common stack to the exported priorities.

### 4.1 Pillar 1 — Frequent Itemsets & Association Rule Mining (`reports/tables/association_rules.csv`, `reports/tables/itemset_rules.csv`)
- **Transactions** over title 1–2-grams (`min_df=8`), `venue` and `doi_prefix` (`X_trans`).
- **Rule features of the submitted pipeline (1-itemsets).** Inside each CV fold (`ref_idx` only), the rules `item → {Y > 1}`, `item → {Y ≥ 4}` and `item → {Y = 1}` get a Bayesian-smoothed confidence (prior weight 8; item count between 6 and 40% of the fold); we average each positive excess above its class prior over the paper’s items. A fourth feature averages smoothed expected gain. Items outside the support range contribute zero excess and the prior gain.

  Mined on all training papers for interpretation, 1–2-item rules are directly readable (Figure 4B): `{answer & doi_10.24963}` is `100%` Label 4–5 (`lift = 3.90x`), `{proceedings}` `100%` Label 1.
- **Frequent 1–3-itemsets with Apriori (`featurize/itemsets.py`; Agrawal & Srikant, VLDB 1994).** A triple is counted only if its three sub-pairs are frequent, and n-grams sharing a word (`set`, `answer set`) never share an itemset, a constraint closed under subsets, so the pruning stays valid. Over the training papers (count ≥ 10): **400 items, 873 pairs, 1,049 triples**.
- **Productive multi-item rules (`reports/tables/itemset_rules.csv`).** We used the *minimum improvement* criterion of Bayardo, Agrawal and Gunopulos (1999). For each rule with at least two items, we compared its confidence with the highest confidence of any rule predicting the same class from a proper subset. The empty subset gives the class frequency. **We chose a threshold of 5 percentage points** for this analysis and kept rules that met or exceeded it. For `Y > 1` / `Y ≥ 4` / `Y = 1`, `119 / 107 / 71` pairs pass but only **`6 / 7 / 16`** triples: most 3-itemsets restate a 2-item rule.

  Examples: `{probabilistic, programming}` (19 papers, `79%` Label 4–5, lift `3.08x`), `{programming, set, venue_kr}` (`92.9%` Label 4–5, `+7.1` points over its best sub-rule), `{computer, verification}` (17 papers, `100%` Label 1).
- **As features (tested and rejected, §5.2.3; in the spirit of CBA, Liu, Hsu & Ma, KDD 1998):** six per-fold summaries of the itemsets a paper matches (maximum confidence per class, mean gain, log counts) did not improve the stack, so the multi-item rules stay a descriptive tool.

### 4.2 Pillar 2 — Unsupervised Topic Clustering (`reports/tables/cluster_profiles.csv`, `reports/tables/topic_cluster_profiles.csv`)
- **Clusters of the submitted pipeline.** The multi-modal TF-IDF `X_text` (title words with venue and DOI-prefix tokens, title character n-grams, authors) is reduced by `TruncatedSVD(32)` and clustered with `KMeans(k=12)`, `KMeans(k=25)` and `AgglomerativeClustering(k=15)` on train + test without labels; out-of-fold smoothed `gain` and `worthwhile` rates give 6 features. The clusters separate the labels (Figure 4A: *answer set programming*, mean `Label = 4.19`; *LICS, ACM DOIs*, `1.81`), but several are venue or publisher groups (NMI with venue `0.654`, `k = 12`).
- **Title-only topic clusters (`featurize/topics.py`, `reports/tables/topic_cluster_profiles.csv`).** Without venue and DOI tokens, NMI with venue drops to `0.109` and NMI with the label rises from `0.041` to `0.062` (`k = 12`): topics that cut across venues still separate the labels, from *answer set programming* (`95.1%` worthwhile) to *games, automata & complexity* (mean `Label = 1.96`). As four per-fold features they did not improve the stack (§5.2.3), so they stay descriptive.

![Topic Clusters and Association Rules](reports/figures/fig4_clusters_and_rules.png)

*Figure 4 — submitted pipeline. (A) mean label and worthwhile rate (W) of the `KMeans(12)` clusters of `X_text`; several clusters are named by venue or DOI tokens (`lpnmr`, `iclp 10 4204`, `cav s2`), the venue effect discussed above. (B) top 1–2-item rules by lift, signed (left: `Label = 1`, right: `Label 4–5`).*

![Title-Only Topic Clusters and Productive Multi-Item Rules](reports/figures/fig5_topics_and_itemsets.png)

*Figure 5 — data-mining refinements of §4.1–4.2 (`scripts/build_dm_tables.py`). (A) worthwhile rate of the title-only topic clusters (`n` = training papers; dashed line: all training papers); the topics separate the labels without venue tokens, and the `conference, international, proceedings` cluster holds all 89 front-matter records.

(B, C) the six most productive 2–3-item rules for `Label 4–5` and for `Label = 1` (bar: share of the matching papers with that label; dashed line: base rate). `doi_10.24963` is the DOI prefix of the IJCAI/KR proceedings; `venue_*` items come from the venue field.*

### 4.3 Pillar 3 & Pillar 4 — Classification, Regression & Fold-Based Feature Engineering
- **Level-1 text models (`fit_predict_level1_block`):**
  - *Sparse TF-IDF (`X_text`)*: 4 ordinal `LogisticRegression(C=1.2)` for $P(Y > k), k \in \{1..4\}$ + 2 `Ridge` ($\alpha=2.5$ gain, $\alpha=3.0$ worthwhile).
  - *Pretrained title embeddings* (`all-MiniLM-L6-v2` + `BAAI/bge-small-en-v1.5`, 768-d, cached in `artifacts/title_embeddings_cache.npz`): `"VENUE: clean_title"` through a pure-NumPy Transformer forward pass (mean pooling for MiniLM, CLS for BGE), with 4 ordinal `LogisticRegression(C=0.6)` + 2 `Ridge` ($\alpha=12.0, 15.0$).
  - *Joint representation* (`X_joint = [X_text, 0.35 * X_emb]`): `LogisticRegression(C=0.8)` for $P(Y > 1)$ and separate Ridge regressions for gain (alpha 4) and worthwhile status (alpha 4). The joint worthwhile score averages the logistic and Ridge outputs. Level-1 test predictions average the CV fold models and a full-train fit 50/50.
- **68 v4 meta-features:** 60 core features (14 Level-1 OOF outputs; 39 fold features from `compute_cross_features`: rule scores, cluster encodings, TF-IDF centroids and top-20 k-NN, exact and normalized co-author graphs, venue / sub-venue / DOI-volume / session smoothing; 7 embedding centroid and top-20 cosine k-NN features) and 8 metadata features (`year`, `title_len`, `is_s2`, `is_ceur`, `is_frontmatter`, `has_no_author`, `vy_dist_end`, `vy_rel_id`).
- **Level-2 (3×5 repeated CV, 15 folds):** `HistGradientBoosting` (100 iterations, 10 leaves, `min_samples_leaf=35, l2=8.0`), regularized `XGBoost` (180 trees, `max_depth=3, min_child_weight=20, reg_lambda=8.0`) and a linear meta-stacker (`Ridge(50.0)` / `LogisticRegression(C=0.4)` on the 60 core features), blended `0.10` joint + `0.20` HGBDT + `0.25` XGBoost + `0.45` linear stacker.

### 4.4 Metric-Driven Post-Processing (`priority = 0` Calibration)
The v4 cutoff is calibrated on `id >= 713` against the full validation and 298-paper split simulations (Figure 2). The calibrated policy **`beta = 0.50`, `keep_ratio = 0.56`** weights $\hat{g}_i$ and $\hat{w}_i$ equally in the exclusion score and orders the kept papers by $\hat{g}_i$ alone. The 15 front-matter test papers and the papers below the cutoff get `priority = 0.0` (`262` excluded); the other `334` (`56.0%`) are mapped uniquely into `[1.000000, 10.000000]`.

![Relevance-Coverage Sensitivity Curve](reports/figures/fig2_metric_sensitivity_curve.png)

*Figure 2 — relevance $Q$, coverage $R$ and the score as functions of the share of papers recommended (out-of-fold predictions on `id >= 713`); dotted: mean over 200 simulated 298-paper splits. Keeping fewer papers raises $Q$ and lowers $R$; the score stays within about `0.01` of its peak between roughly 45% and 65% and peaks at the calibrated 56%.*

### 4.5 From the common stack to each final CSV

All three configurations add 13 columns from centered, normalized E5-large title embeddings and four averaged ordinal probabilities to the 68 v4 features. The linear stacker uses 77 core features. The tree models also see eight static columns, for 85 in total. Each fine-tuned encoder learns four thresholds within the training part of each fold. Five internal fits each reserve one fifth for early stopping. The title models use 64 tokens, batches of 32 and at most eight epochs with patience two (`scripts/build_ft_title_oof.py`). We average their outputs, then average encoders per threshold. The held-out labels do not drive early stopping.

| File | Input to Level-2 | How papers enter and move through the queue |
|---|---|---|
| AVG5S | BGE-small, BGE-base, DeBERTa-v3, SPECTER2 and SciBERT | Keep the top 58% by stack worthwhile score, then remove front matter and order by gain. |
| Science | Same five encoders and stack | Screen at 58% with half the stack score and a quarter each from SPECTER2 and SciBERT. Keep the AVG5S gain order. |
| Blend | AVG3 uses the first three encoders | Screen AVG3 at 54%. Fit the Package V2 combiner on the cached outputs of 27 models. Align the lists by ID and average percentile ranks (50/50). |

For Blend, zeros share the lowest rank in each list. We skip joint exclusions and break exact rank ties in favor of AVG3 priority. AVG3 keeps 322 papers and Package V2 keeps 358, so their mean sets a budget of 340. The exporter assigns positive priorities from 10 down to 1 along that ordering. Sections 5.2.5–5.2.6 document how we chose these variants.

---

## 5. Method Evaluation, Error Analysis, and Fairness

### 5.1 Validation Design, Sampling Bias & Fairness
- **Baseline.** We compare against recommending every paper at the same positive priority. The evaluator breaks these ties by ascending ID as text. This policy uses exactly the same rows and metric as the learned methods. The course Public benchmark applies separately under Rules §4.
- **Protocol:** **3×5 repeated stratified cross-validation** (`15` folds, `seed=42`, stratified by `venue + Label`) over all 2,494 training papers (`id < 713` weighted `0.7`); **the primary metrics use the 1,781 target-population papers (`id >= 713`)**.
- **Tuning and nesting:** only the exclusion cutoff is tuned inside a run (`select_cutoff`: `beta ∈ {0, 0.25, 0.5}` × keep `0.50–0.64`, best mean over 200 simulated 298-paper splits). Choosing it inside a 5-fold nested CV gives **`0.6032`** against `0.6046` in-sample; nesting the full procedure (`run_nested_cutoff_procedure`, keep applied within each held-out fold as on the test file) also gives `0.6032` at seed 42 and is `0.0020 / 0.0029 / 0.0073` below the in-sample split simulation at seeds 42 / 43 / 44.
- **Hand-set choices:** the settings of §4.3, the weight `0.7` and the boundary `id >= 713` were set by hand on the same pool, without a logged search, and frozen at v4 (2026-11-18), so these estimates reflect choices made on this pool. Halving or doubling each hand-set group moves mean `AUC(y>1)` and Priv-298 by at most `0.003` (13 variants, Appendix C): v4 sits on a flat region.
- **Splits and related papers.** Test and train papers share authors and proceedings volumes. The main stack uses row-level folds to model this setting. At seed 42 all six repeated normalized title groups span folds in each repeat. Five of the 16 affected rows enter the scoring pool. This can inflate local estimates. Package V2 groups normalized titles within its own five folds. We align the branches by ID and score the same rows, although their fitting partitions differ. Holding out whole authors or volumes would test transfer to unfamiliar groups.
- **Relevance versus coverage** (out-of-fold, `id >= 713`):

  | Policy | Score | $Q$ (relevance) | $R$ (coverage) | Papers kept |
  | :--- | :---: | :---: | :---: | :---: |
  | Recommend everything, unranked (baseline) | `0.4917` | `0.3260` | `1.0000` | `100%` |
  | Final ranking, no exclusion | `0.5324` | `0.3628` | `1.0000` | `100%` |
  | **Final ranking + calibrated exclusion (submitted v4)** | **`0.6046`** | `0.5084` | `0.7457` | `56%` |
  | Same, cutoff chosen inside 5-fold nested CV | `0.6032` | `0.5164` | `0.7250` | — |
  | Same, full cutoff procedure nested (grid, criterion and per-fold keep as submitted) | `0.6032` | `0.5114` | `0.7353` | — |

  Ordering alone raises relevance only from `0.326` to `0.363`; exclusion gives up a quarter of the coverage for `+0.146` relevance. On 298-paper splits, perfect exclusion with our ordering would reach about `0.74`, perfect ordering with our exclusion only about `0.64` (current `0.62`): the costly errors are worthwhile papers excluded and `Label = 1` papers kept (§5.3).
- **Audits of this protocol (Appendix C).** The label-flip tests cover first-order leakage only: Level-2 trains on meta-features from other folds, whose Level-1 fits could see the evaluation fold's labels, so the historical cross-validation is optimistic. On strict outer holdouts of 596 papers (`scripts/outer_validation.py`), F's historical predictions scored `+0.00954` and `+0.00269` above the strict ones in the two cohorts. We use cross-validation for screening. Strict holdouts cover earlier procedures (Appendices C–D). The trio selected on 14 December has only the paired simulation in §5.2.6.
- **Rule 7 disclosures (resources in §6.5).** TF-IDF, SVD, clusterings, the author graph, block positions and title embeddings use train + test metadata without labels, and Package V2 does the same for its TF-IDF, SVD, clusters and neighbour features; only the two rejected pre-training candidates of Appendix A also train on unlabelled test titles; among the files built with this repository, external paper metadata is used only in experiments, in the deselected file `58546335`, in four trial uploads (`59131515`, `59478260`, `59750721`, `59835154`) and, through Package V2, in the blend of the final set (`59784272`); it was retrieved by DOI and, for Package V2, also by title. No test label or leaderboard feedback is used as a feature.

### 5.2 Ablation Results (`reports/tables/validation_summary.csv`, Figure 3)

| Model / Ablation Stage | Raw Val (`id>=713`) | Val $Q$ | Val $R$ | Private-298 Sim Mean $\pm$ Std | Worth AUC | Gain RMSE | Spearman $r$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_Recommend_All_Unranked` | `0.4917` | `0.3260` | `1.0000` | `0.4948 ± 0.0224` | `0.5000` | `0.4534` | `0.0000` |
| `Pillar2_Clustering_Only` | `0.4982` | `0.4176` | `0.6172` | `0.5082 ± 0.0236` | `0.5954` | `0.3101` | `0.2269` |
| `Pillar1_Association_Rules_Only` | `0.5594` | `0.4674` | `0.6966` | `0.5732 ± 0.0206` | `0.7343` | `0.2985` | `0.4895` |
| `Pillar3_4_TFIDF_Only` | `0.5830` | `0.4888` | `0.7221` | `0.5973 ± 0.0210` | `0.7584` | `0.2652` | `0.5609` |
| `Pillar3_4_Embeddings_Only` | `0.5849` | `0.4978` | `0.7089` | `0.5977 ± 0.0213` | `0.7599` | `0.2634` | `0.5614` |
| `Level1_Joint_TFIDF_Emb` | `0.5968` | `0.5022` | `0.7353` | `0.6102 ± 0.0211` | `0.7791` | `0.2552` | `0.6041` |
| `Meta_HistGBDT` | `0.6013` | `0.5055` | `0.7420` | `0.6149 ± 0.0206` | `0.8016` | `0.2428` | `0.6263` |
| `Meta_Linear_Stacker` | `0.6029` | `0.5068` | `0.7439` | `0.6167 ± 0.0210` | `0.8016` | `0.2481` | `0.6135` |
| `Meta_XGBoost` | **`0.6048`** | **`0.5086`** | **`0.7457`** | `0.6181 ± 0.0211` | `0.8018` | **`0.2418`** | **`0.6279`** |
| `Final_Ensemble_No_Cutoff` | `0.5324` | `0.3628` | `1.0000` | `0.5563 ± 0.0193` | **`0.8039`** | `0.2444` | `0.6237` |
| **`Final_Ensemble_Calibrated`** | `0.6046` | `0.5084` | `0.7457` | **`0.6186 ± 0.0209`** | **`0.8039`** | `0.2444` | `0.6237` |

Each pillar alone beats the baseline, stacking is best, and the calibrated exclusion adds **`+0.0623`** on the split simulation (`+0.0722` on full validation).

![Ablation Study Across Pillars](reports/figures/fig3_pillars_ablation.png)

*Figure 3 — the ablation table as bars (full-validation score) with the 298-paper split simulation (dot: mean, whiskers: ± std). Orange: no exclusion; green: the submitted calibrated ensemble.*

**What each group adds (leave-one-group-out, corrected t-test; table in Appendix A).** With `PAPER_PRIORITY_ANALYSIS=1`, we removed one feature group at a time and refitted Level-2 on the same five folds in each of three repeats. We paired each result with the full model’s result on the same held-out papers (`id >= 713`). We tested the 15 paired differences with the two-sided corrected repeated k-fold t-test described by Bouckaert and Frank (2004). It uses the variance correction of Nadeau and Bengio (2003) to account for overlapping training sets. See [per-fold results](reports/tables/ablation_folds.csv) and [group summaries](reports/tables/ablation_groups.csv).

Only the venue and session encodings carry information that no other group has (`ΔAUC −0.0062 / −0.0071 / −0.0051` at seeds 42 / 43 / 44, corrected `p = 0.005 / 0.006 / 0.11`). The title enters through five routes (TF-IDF, embeddings, the joint block, rules over title items, clusters of title words), so removing any one costs at most `0.003` AUC: the pillars overlap rather than lack information. No removal helps consistently, so the submitted model stays as it is.

**Extensions measured after v4 (Appendix A).** Each sat behind an opt-in switch, leaving the submitted file unchanged, and was judged by a rule fixed before its runs: `AUC(y>1)` at least `+0.010`, or the Private-298 simulation at least `+0.005`, consistently over seeds 42, 43 and 44. Two met it, e5-large + Qwen3-Embedding-4B with the regularisation chosen inside each fold (T2) and the fine-tuned BGE-small block (F), and only F kept its gain on the early papers (§5.2.1–5.2.2).

Seven Level-2 or list-level variants (ranking objectives, Burges, 2010; ordinal or hurdle expected gain; seed bagging; seed or model averaging; a per-batch list length) stayed between `−0.0019` and `+0.0008` (Appendix A). Ordering the same kept set by the true labels would add `+0.014`, so better ordering needs better predictions of the label itself, not another loss.

#### 5.2.1 Stronger Title Encoders and Paper Content
Each frozen-encoder candidate is one extra 13-column block (4 ordinal `LogisticRegression` + 2 `Ridge` Level-1 outputs and 7 top-20 cosine k-NN features); a fine-tuned candidate adds four out-of-fold `P(y>k)` columns. All ran with the full protocol. Appendix A summarises the results. Sections 5.2.5 and 5.2.6 explain the later selection rules.

- **Title signals were stronger.** Abstract, TLDR and SPECTER2 blocks reach block AUC `0.62`–`0.68` against `0.77`–`0.78` for titles; they add at most `+0.0023` AUC alone and `+0.0006` on top of e5-large. The measurements describe predictive utility. They cannot reveal how the annotator read a paper.
- **Off-the-shelf encoders give small gains.** `intfloat/e5-large-v2` on titles is the best single block (`+0.0083` AUC over v4, positive in every seed) but stays below the `+0.010` threshold. Qwen3-Embedding 0.6B and 4B, much stronger on public benchmarks, do not beat it. Large encoders crowd all titles into a narrow cone (mean pairwise cosine `0.80` for gte-large, `0.20` for MiniLM), so every extra block first subtracts the mean embedding.
- **T2 meets the rule but does not replicate.** e5-large + Qwen3-Embedding-4B with the regularisation chosen inside each fold gains `+0.0132` AUC and `+0.0071` Priv-298 over v4, and again on the unused seeds 45–47. On the 713 early papers its gain over e5-large is `−0.0002`, and on the Public board it scored `0.0099` below e5-large where a paired simulation expected `+0.0051 ± 0.0059` (`reports/tables/public_vs_cv.csv`).
- **F is the only large gain that replicates.** `BAAI/bge-small-en-v1.5` is fine-tuned inside each of the 15 folds: the fold's training rows are split into five parts, five encoders are each trained on four parts and stopped early on the fifth, and their mean predicts the fold's evaluation rows. At seeds 42 / 43 / 44 it adds `+0.0181 / +0.0193 / +0.0190` AUC over the e5-large configuration (corrected `p = 0.0009 / 0.0005 / 0.0002`) and `+0.0057 / +0.0091 / +0.0079` on the split simulation, and as much on the unused seeds 48–50. The gain appears in every venue and is largest where the stack was weakest (`lics` `0.732 → 0.763`). On the early papers it is smaller, `+0.0065 ± 0.0051` (ICLP `+0.0040`, KR `+0.0140`; `reports/tables/early_rows_check.csv`).
- **Leakage check of F.** Flipping the labels of the evaluation rows leaves their predictions bit-identical, while flipping the training labels changes them (`scripts/check_ft_title_oof.py`); the pipeline refuses a cache built for other folds.
- **Later candidates fell short of the original thresholds** (§5.2.5–5.2.6). More, larger or domain-adapted fine-tuned encoders, TabPFN, venue-aware inputs, pairwise and binary heads, and other list lengths all failed the rule. The fine-tuned encoders are interchangeable readers of the same titles: removing any one of five costs at most `0.002` AUC.

#### 5.2.2 Cutoff Robustness and the Final Selection
The cutoff assumes the `59.4%` worthwhile rate of the pool (Insight 5), yet v4's Public score lies `+1.7` std above the simulation. A **test-like simulation** therefore draws 596 pool papers (natural rate, or exactly `65%` worthwhile), sets the threshold at the `(1 − keep)` quantile **of those 596**, as on `Test.csv`, and scores both 298-paper halves. At `65%` the optimum moves from `keep ≈ 0.56` to `0.60–0.64`, but the curve moves by only `±0.003`; a higher rate explains about `+0.01` of the Public/CV gap, not all of it.

**Choosing the final set.** Kaggle uses the highest Private score among up to three selected submissions. We estimate that maximum with paired draws. Each procedure ranks the same batch of 596 papers and is scored on the same 298-paper half. We take the best score in each set, then average over draws. The 14 December comparison reuses fixed pool priorities for the Package V2 branch (§5.2.6). The initial set used 1,000 draws at each of three seeds. The early sets containing F used 4,000 draws at seed 42 (`scripts/final_set_sim.py` at commit `b9946fc`, `reports/tables/final_set_sim.csv`).

| Step | Change | Basis |
| :--- | :--- | :--- |
| Initial | set C = {e5-large + external, e5-large at `keep = 0.60`, v4} | ties for the highest simulated E[max] at the natural rate (`0.6231`), second at `65%` |
| 2026-11-24 | T2 replaces e5-large at `0.60` | T2 met the acceptance rule (§5.2.1) |
| 2026-11-25 | F replaces T2 | F met the rule on two seed sets and keeps a gain on the 713 early papers; T2 does not |
| 2026-11-25 | F at `keep = 0.64` replaces v4 | E[max] of the sets that contain F: `0.6306` / `0.6432` (natural / `65%`) against `0.6298` / `0.6401`; plain e5-large stands in for e5-large + external |
| 2026-12-04 | AVG3 replaces e5-large + external | rule registered before the run on a reserve cohort of 596 pool papers (Appendix D) |
| 2026-12-13 | blend of AVG3 and Package V2 replaces F at `keep = 0.64` | below its registered threshold; selected by a team decision after its result was known (§5.2.5) |
| 2026-12-14 | AVG5S and Science replace standalone AVG3 and F. Blend stays. | paired best-of-three improves in all six comparisons (§5.2.6) |

- **Accepted costs of the AVG3 step.** AVG3 (F with the mean of three fine-tuned encoders) failed the pool screen, its gain is not replicated on the early papers, the reserve cohort belongs to the pool, and no selected file is now free of the fine-tuned block. AVG3 was also designed after the Public scores of its bge-base and DeBERTa-v3 parts were known, so its nomination is not independent of the Public board; the pool evidence alone could not admit it.
- **Role of the Public leaderboard.** Until 2026-12-04 no set was chosen by its own Public score. The team knew an earlier blend score on 13 December (§5.2.5) and the trial scores at the final check on 14 December (§5.2.6). In a retrospective simulation, picking the best Public score among 10–30 cutoff variants raised the Public score by `0.003–0.005` and gave a Private score about `0.005` below F. The files uploaded from 2026-11-29 only to observe the Public score are listed in [`docs/public-observations.md`](docs/public-observations.md).
- **Variability.** The simulated differences between candidate sets (below `0.004`) are far below the std of the maximum (`≈ 0.019`): the set is a hedge, not evidence.

#### 5.2.3 Itemset and Topic-Cluster Features
The refinements of §4.1–4.2 (6 itemset and 4 topic columns, computed per fold from the reference rows) pass the acceptance rule neither alone nor together (Appendix A), so no submitted file uses them. Alone, the title-only topics carry more label signal than the venue-driven clusters (`0.661` vs `0.595` AUC) and the best itemset column less than the averaged 1-item rule score (`0.711` vs `0.734`), but the stack already sees the same title words through the Level-1 models and the k-NN features.

#### 5.2.4 Pseudo-Test of the Whole Pipeline
Test rows take their fold features from the whole training set, out-of-fold rows from the 80% reference of their fold, a difference the cross-validation cannot see. We therefore built a **pseudo-test** (`scripts/pseudo_test.py`): hide the labels of one stratified quarter of the pool (445–446 papers), run the whole pipeline with that quarter as the test set and score it with the competition metric, for 4 quarters × seeds 42 / 43 / 44.
- **End-to-end estimate.** The v4 code path scores `0.6109 ± 0.0104` over the 12 quarters (with 18% fewer training papers), close to the Private-298 simulation (`0.6186 ± 0.0209`), which provides a historical check on v4. The three final pipelines have no equivalent outer check.
- **No asymmetry effect.** Averaging the test features over the five fold references instead changes the score by `−0.0001` on average, with both signs within every seed, so the default is kept.

#### 5.2.5 Blend with a Teammate's Second Pipeline
Hồng Chấn Phước developed Package V2 independently within our course team. The team reports receiving the lecturer’s approval for this specific collaboration. The members exchanged code and predictions on 2026-12-12 and merged the Kaggle entries on 2026-12-13. This chronology matters under Assignment Rules §7 and Kaggle Foundation Rules §5 and §6.

Package V2 learns weights for 27 models, including TF-IDF and metadata models, LightGBM, CatBoost, XGBoost, a multi-task MLP and ten fine-tuned encoders (SPECTER2, SciBERT, bge-large, e5-large and UAE-large). The encoders use titles alone or with paper context. Package V2 also uses abstracts, topics, keywords and authors from OpenAlex and Crossref (§6.5).

- **One candidate, one formula.** Before the blend or any retrained model had an out-of-fold score, we fixed the formula (mean of the percentile ranks of AVG3 and Package V2; number of kept papers = mean of the two) and the rule: at least `+0.005` over AVG3 on 500 paired 298-paper draws at each of the seeds 42 / 43 / 44. It is the 61st configuration measured on the pool and was scored once. The details of the retraining were added to the rule after the Public score of the earlier upload (see below) was known; the formula and the threshold were not changed.
- **Choices inside Package V2.** Its author's code chooses the formula of its blending layer among four candidates by log loss (worthwhile) and squared error (gain) on the out-of-fold predictions of the pool. We kept the formula it chose as a constant, so this is one more selection made on the same pool.
- **Retraining.** The original code picks the best epoch and the tree count on the fold it is scored on, which makes its out-of-fold scores optimistic. We retrained all 27 models with the same folds, seeds and hyperparameters, but with the last epoch for neural models and with tree counts chosen on 20% of the fold's training rows. Package V2 then scores `0.6265` on the split simulation, against `0.6293` reported by its author; the hardware and numeric precision also differ, so the gap is not due to the epoch choice alone.

| Seed of AVG3 | AVG3 | Package V2 | Blend | Blend − AVG3 (SD over draws) |
| :---: | :---: | :---: | :---: | :---: |
| 42 | `0.6317` | `0.6265` | `0.6334` | `+0.0017` (`0.0056`) |
| 43 | `0.6310` | `0.6265` | `0.6322` | `+0.0012` (`0.0061`) |
| 44 | `0.6303` | `0.6265` | `0.6320` | `+0.0017` (`0.0062`) |

**Result: below the registered threshold.** The gain is positive at every seed but about a third of the required `+0.005`, and the blend wins only `60–62%` of the draws.

**Decision: selected anyway, as a change of rule.** On 2026-12-13, after the result above was known, the team decided that any measured improvement is enough to update the final set, and the blend replaced F at `keep = 0.64`. The decision was taken with these facts in view:
- In the simulation of §5.2.2 (2,000 draws each), the swap changes the expected best-of-three score by `+0.0017 / +0.0022 / +0.0029` at the natural worthwhile rate and by `−0.0003 / +0.0013 / +0.0027` at `65%`, for seeds 42 / 43 / 44. This is at most about a seventh of the std of one 298-paper half (`≈ 0.02`). The 13 December set retained standalone AVG3 and F. The scripts behind this comparison and the table above are not in the repository, and `final_set_sim.csv` does not cover the blend.
- It is not independent of the Public board: an earlier blend with the teammate's original predictions (`59750721`, uploaded for observation) had already scored `0.67257`, the highest score of the files built with this repository at the time. The selected file, built from the retrained models, was uploaded after the decision and scored `0.67286` (`59784272`).
- The out-of-fold scores keep an indirect label dependency (label-based features and the blending layer use models that saw the scored fold), so they screen candidates and do not estimate the Private score.

**Package V2 on its own.** Its author's file `59538092` (cutoff learned by nested cross-validation) has a higher Public score, `0.67483`. We therefore measured that cutoff rule too, on the retrained models and with the criterion written down first. Alone it scores `0.6280` in the 298-paper simulation, `0.0040–0.0053` below the blend at every seed. Blended with AVG3 it differs from the selected blend by `−0.0014 / +0.0004 / +0.0000` (seeds 42 / 43 / 44). In the best-of-three simulation it had to be ahead in all six measurements (three seeds, natural and `65%` worthwhile rate) to enter the set. In place of F it gives `−0.0001` to `+0.0005`, in place of AVG3 `−0.0003` to `+0.0006`: ahead at every seed at the `65%` rate, but not at the natural one. Neither criterion was met, so this test left the 13 December set unchanged.

**Re-look under the relaxed rule.** On 2026-12-13 we also re-scored earlier candidates against the blend, with the list of each round written down before it was scored. These measurements use the same pool again and come on top of the 61 configurations.
- *27 candidates from earlier models (10 single configurations, 17 combinations):* none beats the blend at all three seeds. Taking the best of them on one half of the pool loses `0.0029` on the other half.
- *90 other sets of three files:* 22 are ahead in all six measurements, but choosing the best set on one half loses `0.0004` on the other.
- *Four averages with one to three more of our fine-tuned encoders in place of AVG3:* all are below the blend at seed 42 (`−0.0026` to `−0.0050`), and the two measured at all seeds are below it at each.
- *SPECTER2 and SciBERT fine-tuned inside our folds (seed 42 only):* averaged with the three encoders of AVG3, or with five of our encoders, they raise `AUC(y>1)` from `0.8348` to `0.8400` in both cases and the 298-paper score by `+0.0033` and `+0.0023` over AVG3 (`+0.0016` and `+0.0006` over the blend). The two candidates fixed in advance were these averages blended with Package V2; they are `0.0028` and `0.0017` below the selected blend, so this experiment stopped at seed 42. We later tested the five-encoder average on its own at all three seeds (§5.2.6).

**Reproduction.** `configs/blend-avg3-pkgv2.env` rebuilds the file from `artifacts/pkg_v2_preds.npz`, the predictions of the 27 retrained models (no labels). `scripts/package_v2/train_all.sh` trains these models (about 11 hours on an Apple M1 Pro) and `scripts/build_partner_cache.py` collects their predictions; README §7 gives the commands. The retrieved OpenAlex / Crossref metadata is not in the repository because it contains abstracts (SHA-256 of the file we used: `4cd8e788c2d6fa57fd98a8bf48d248427f9d05daa56864055687f0427f260965`). The public APIs change over time, so retraining from scratch can give different predictions; the committed cache is the reference.

The cache was made with the author's original code. We then rewrote that code as `scripts/package_v2/`, kept only what the 27 models need, and checked it against the original with the same metadata and encoder vectors. All 366 features agree within `4e-5`; the largest differences are two Ridge scores, within the tolerance of the iterative solver. On the original features the boosting models give the same predictions. With the recomputed features, the predictions of the 17 models that are not fine-tuned encoders correlate above `0.999` with the original ones. For the fine-tuned encoders, the ten sets of input texts are identical, and a short CPU run with SPECTER2 on each of the three text types (190 papers, five folds, one epoch) gives identical predictions; the ten encoders were not retrained in full. The metadata step was rewritten to respect the rate limits of the APIs. It gives the same records as the original on simulated API answers and was tried on 40 unrelated titles with the real APIs; the full download was not repeated. A blend rebuilt from the 17 retrained models and the ten original encoder predictions keeps the same 340 papers as the submitted file, with a rank correlation of `0.999998`.

#### 5.2.6 Final comparison on 14 December

**AVG5S.** We added SPECTER2 and SciBERT to the three AVG3 title encoders (BGE-small, BGE-base and DeBERTa-v3). Each member predicts four probabilities, `P(y > k)` for `k = 1…4`, in the same held-out folds. For each repeat we average the five predictions per threshold and pass just four columns to Level-2. We use equal weights and round the mean to float32 to reproduce the original cached mean. The seed-42 stack selects `beta = 0` and `keep = 0.58`.

**Science.** Let `g` and `w` denote the AVG5S stack's predicted gain and probability of a worthwhile paper. Science ranks by the same `g` and changes only the score used to keep papers. It uses `0.50 w + 0.25 P_SPECTER2(y > 1) + 0.25 P_SciBERT(y > 1)` with a fixed keep fraction of 0.58. The usual front-matter filter applies. Both files keep 346 papers. They share 331, including the same top 50 in order. Blend shares 326 papers with AVG5S and 324 with Science. Blend uses the original AVG3 branch throughout (§5.2.5).

**Decision rule.** Before the three further uploads we preferred Science alongside AVG5S and Blend. The earlier, stricter screen against F was not met. AVG5S had corrected AUC `p` values of `0.003420 / 0.001907 / 0.002430` against `0.05 / 62 ≈ 0.000806`. Science improved the 200-draw score by `0.003023 / 0.002780 / 0.001073`, below `0.005` at every seed. Its AUC improvement exceeded `0.010` only at seed 44. Only aggregated predictions were available for the Science comparison, so we report no per-fold significance test for it. Under the revised rule, the proposed set had to improve the mean best-of-three at seeds 42, 43 and 44 in **both** label mixes. Only seed 42 is deployed.

**Paired check.** After the Public results were visible, we fixed the comparison and ran a fresh sequence of 2,000 draws per seed and scenario (random seed 140726). In each draw we applied each procedure to the same 596 papers, scored the same 298 and took the best score within each set. AVG5S, Science and the AVG3 branch of Blend apply the cutoff within each 596-paper batch. The Package V2 branch reuses a fixed set of pool priorities across seeds, so its own cutoff precedes sampling. Public scores did not enter the calculation. The single-method estimates in README §5 instead apply all thresholds on the full pool.

| Set | Natural label mix | 65% worthwhile |
|---|---:|---:|
| F, AVG3, Blend (13 December) | 0.633807 | 0.643693 |
| F, AVG5S, Blend | 0.635127 | 0.645203 |
| **Science, AVG5S, Blend (selected)** | **0.635789** | **0.645826** |
| AVG5S + Package V2 before cutoff, AVG5S, Blend | 0.635610 | 0.646144 |
| AVG5S at keep 0.64, AVG5S, Blend | 0.635471 | 0.647008 |

Mean gain of the selected trio over the 13 December set, calculated before rounding the scores above.

| Scenario | Seed 42 | Seed 43 | Seed 44 | Mean gain |
|---|---:|---:|---:|---:|
| Natural label mix | +0.002639 | +0.002037 | +0.001270 | +0.001982 |
| 65% worthwhile | +0.002656 | +0.002330 | +0.001412 | +0.002133 |

Of 12,000 paired draws, 6,224 improved, 3,886 tied and 1,890 declined. The keep-0.64 alternative did better in the 65% scenario. The selected set had the highest mean at the natural rate, our primary assumption (Insight 5). Repeated draws and seeds reuse the same 1,781 labels and share the Level-2 dependencies of §5.1. These results provide no independent holdout confirmation.

**Scope before the Private results.** We checked 139 valid CSVs from 140 team attempts. One attempt failed. Compatible out-of-fold data covered 20 uploads representing 15 methods, including approximations of earlier rules. We compared the 455 possible trios as a sensitivity check. None beat the proposed set in all six comparisons. Six other uploads had only individual estimates and 113 lacked comparable predictions. Their CSVs support overlap checks only.

**Reproduction.** README §4 reproduces the selected CSVs from frozen caches. Science and AVG5S share the same stack diagnostics, with the Science score logged separately. The three-seed comparison used local experiment archives. The packaged seed-42 files suffice to verify the submissions, while repeating the selection study requires the archived predictions for the other seeds and methods.

**Sensitivity to the unknown label mix.** In a follow-up check we reweighted labelled rates to the visible test composition. Matching venues gives 59.83%, and matching venue and year gives 59.98%. Matching venue and within-venue score quintiles gives 61.96% with five-encoder probabilities and 61.63% with stack probabilities. These estimates require stable within-group rates. Out-of-fold and test scores may differ systematically. None of these estimates uses Public scores, hidden membership or test labels.

With AVG5S and Blend fixed, replacing Science by the 64% screen changes the simulated best score by −0.000092 under venue/year matching, +0.000411 under encoder-score matching and +0.000335 under stack-score matching (4,000 paired batches per seed and scenario, averaged over seeds 42–44). At seed 42 the 64% screen wins all three of those checks. The direction changes across seeds for venue/year matching. We retained the set because the alternative did not win consistently across assumptions. This is a sensitivity analysis on reused data.

### 5.3 Representative Error Analysis

**Final policies at seed 42.** We score the same 1,781 labelled rows and use the final screen or rank blend for each method. FP counts rating-1 papers kept. FN counts worthwhile papers excluded. The last column is a subset of FN. Counts in this table refer to the labelled pool, separate from the 596 test papers.

| Policy | Score | Q | R | Kept | FP | FN | Missed ratings 4–5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v4 reference | 0.6046 | 0.5084 | 0.7457 | 996 | 207 | 269 | 21 |
| AVG5S | 0.6196 | 0.5104 | 0.7883 | 1,033 | 199 | 224 | 17 |
| Science | 0.6164 | 0.5088 | 0.7817 | 1,033 | 206 | 231 | 16 |
| Blend | 0.6185 | 0.5211 | 0.7609 | 988 | 183 | 253 | 18 |

AVG5S recovers 45 additional worthwhile papers compared with v4 while admitting eight fewer rating-1 papers. Science swaps 47 papers at the same list size. It adds 24 worthwhile papers and drops 31, yet misses one fewer highly rated paper. Blend has the highest relevance and the fewest false positives of the three. Its shorter list costs 29 worthwhile papers relative to AVG5S. CAV and LICS account for 196 of 224 misses for AVG5S, 201 of 231 for Science and 231 of 253 for Blend. These venue differences matter because a single threshold can hide useful papers in less favored subjects.

The following detailed breakdown uses the v4 reference and [its error table](reports/tables/error_analysis.csv).
**Where the errors are.** v4's out-of-fold predictions and cutoff by subgroup (`id >= 713`; the score is the metric restricted to the subgroup; `reports/tables/subgroups.csv` from `scripts/subgroup_diagnostics.py`):

| Subgroup | Papers | Worthwhile | Kept | AUC(y>1) | Score | Worthwhile excluded | `Label = 1` kept |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lpnmr` | 116 | `81.9%` | `92.2%` | `0.897` | `0.768` | 2 | 14 |
| `kr` | 404 | `71.8%` | `81.4%` | `0.848` | `0.699` | 18 | 57 |
| `cav` | 657 | `54.3%` | `47.6%` | `0.794` | `0.588` | 113 | 69 |
| `lics` | 604 | `52.3%` | `40.9%` | **`0.717`** | **`0.490`** | **136** | 67 |
| title ≤ 5 words | 370 | `62.4%` | `53.5%` | `0.785` | `0.607` | 69 | 36 |
| title 6–9 words | 925 | `60.1%` | `56.9%` | `0.791` | `0.605` | 143 | 113 |
| title 10–14 words | 404 | `61.6%` | `61.4%` | `0.799` | `0.633` | 53 | 52 |
| no authors | 124 | `42.7%` | `41.9%` | `0.953` | `0.698` | 8 | 7 |
| **all** | **1,781** | `59.4%` | `55.9%` | `0.804` | `0.605` | **269** | **207** |

`lics` and `cav` hold `249` of the `269` worthwhile papers that the cutoff excludes: their titles separate the reader's interests less well (AUC `0.72` and `0.79` against `0.85`–`0.90`), and the shared cutoff keeps fewer of their papers than are worthwhile (`41%` kept vs `52%` worthwhile in `lics`). Title length matters little below 15 words; papers without authors are easy, many being front matter.

**Which ratings are confused (`reports/tables/label_levels.csv`).** The same out-of-fold predictions by rating:

| Label | Papers | Kept | Mean predicted `P(y>1)` | AUC against `Label = 1` | Excluded |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 723 | `28.6%` | `0.447` | — | 516 |
| 2 | 371 | `54.7%` | `0.580` | **`0.688`** | **168** |
| 3 | 317 | `74.8%` | `0.667` | `0.795` | 80 |
| 4 | 243 | `91.8%` | `0.781` | `0.906` | 20 |
| 5 | 127 | `99.2%` | `0.876` | `0.970` | 1 |

The model almost never drops a paper that the reader rates 4 or 5. Its errors sit on the lowest boundary: `Label = 2` is separated from `Label = 1` with AUC `0.69`, and 168 of the 269 excluded worthwhile papers are `Label = 2`.

AVG3 showed the same pattern (`0.727 / 0.834 / 0.928 / 0.975`). To reproduce these diagnostics, use `PAPER_PRIORITY_ANALYSIS=1` with `configs/blend-avg3-pkgv2.env` and run the same script in the same temporary reports directory. The analysis tables cover AVG3 before rank blending.

The boundary between ratings 1 and 2 may reflect both limited metadata and an inconsistent preference. The two conflicting title groups cannot separate these explanations. A second set of ratings from this reader would help quantify repeatability.

**What the 1↔2 boundary costs (`reports/tables/exclusion_oracle.csv`).** Same predictions and order, exclusion decisions corrected on the whole pool:

| Exclusion decisions | Score | $Q$ | $R$ | Papers kept |
| :--- | :---: | :---: | :---: | :---: |
| As submitted (v4) | `0.6046` | `0.5084` | `0.7457` | `55.9%` |
| `Label = 1` and `Label = 2` decided correctly, the rest as submitted | `0.6973` | `0.5673` | `0.9045` | `53.7%` |
| All decided correctly (keep exactly `y > 1`) | `0.7234` | `0.5667` | `1.0000` | `59.4%` |

The boundary between ratings 1 and 2 accounts for `0.093` of the `0.119` that perfect exclusion would add on this pool.

**Would venue-specific cutoffs help?** The offset-only likelihood-ratio test gives `p = 0.23`. The venue-by-score interaction gives `p = 0.017`, so slopes may differ. The predictive test is less promising. Per-venue offsets change out-of-fold score by `+0.0001 ± 0.0003`. Adding slopes changes it by `−0.0015 ± 0.0004` (`venue_calibration.csv`). A TF-IDF classifier trained on one venue also trails the pooled classifier in LICS (AUC 0.637 vs 0.672) and CAV (0.711 vs 0.740). We kept the shared rule. These checks do not rule out better features for these venues.

**Representative cases.** Top-ranked `Label = 1` papers match positive topics and active co-authors (`id=1763`, *PAYNT*, `pred_worth=0.9353`; `id=1727`, *Trainify*); excluded `Label >= 4` papers are niche or keyword-poor (`id=2995`, `lics` proof complexity; `id=3049`, *"Duality in Computer Science."*, `Label=5.0`; `id=1926`, *"The Move Prover."*, no authors).

### 5.4 Data Mining Coverage Assessment & Known Issues Encountered

#### Data Mining Techniques Applied vs Scope Boundaries
- **Applied:** the four CO3029 approaches (§4.1–4.3), plus similarity search and graph propagation (top-20 cosine k-NN, co-author propagation `A_mat @ C_mat`, `id`/`doi_chap` smoothing) and rule-based noise filtering (`is_frontmatter`).
- **Omitted, with evidence:** collaborative filtering (a single annotator); itemsets of 4+ items (3-itemsets already rarely beat their subsets, §4.1); deep, `MLP` or `ExtraTrees` stacks (higher variance across multi-seed nested CV than linear + regularized GBDT); standalone content blocks for AVG5S and Science (§5.2.1). Blend retains the metadata used by Package V2 (§5.2.5).

#### Current Issues & Limitations Tracked
1. **Shared DOIs:** prefix mapping blocks URL-to-label leakage, but the shared CEUR link still groups unrelated papers in the volume features; masking DOIs shared by several titles (`dup_or_missing_doi`) improves a 5-fold linear stacker slightly (`AUC: 0.7972 -> 0.7977`).
2. **Prior shift** between `id < 713` and `id >= 713` (Insight 1).
3. **Cold start:** `162 / 596` (`27.2%`) test papers have no known training co-author (41 of them have no authors).
4. **Venue ceiling** in `lics` and `cav` (§5.3).
5. **Split variance (`± 0.0209`):** each board scores only `298` papers; tuning the cutoff toward Public noise hurt earlier (`keep=0.96` scored `0.5474` in CV vs `0.6046`).
6. **Embedding cache:** without `artifacts/title_embeddings_cache.npz` or local HuggingFace weights, the pipeline warns and falls back to zero embeddings (`AUC ~ 0.758`); rebuilding the cache uses a different tokenizer (README §8), changes 69 of 3,090 titles and swaps 4 papers, so the committed cache is the reference.
7. **Train/test reference asymmetry:** test-row fold features use the full training set as reference (`auth_log_cnt` mean `1.17 → 1.30`); the pseudo-test finds no effect (§5.2.4).
8. **Calibration grid edge:** `beta = 0.50` is the largest value searched; widening the grid to `[0, 1]` changes the in-sample score by less than `0.001`.
9. **Fine-tuned block (opt-in, §5.2.1):** its predictions are read from a cache built outside the project environment; fine-tuning on the GPU is not bit-reproducible, so a rebuilt cache differs slightly from the committed one, and test rows average 25 fine-tuned models where out-of-fold rows average 5 — an asymmetry the cross-validation cannot see and no pseudo-test has measured yet.

### 5.5 Submission Record
The three selected CSVs are preserved in `reports/submissions/`. README §4 lists their configurations, expected SHA-256 hashes and commands. The default run still reproduces v4 for the report. Commit `86bc65b` retains the standalone F and AVG3 files. The tag `archive/full-experiments` preserves v4 and earlier configurations.

We selected these three files on 14 December, before the Private results were available. We verified their [Kaggle submission records](https://www.kaggle.com/competitions/assignment-data-mining-261/submissions) on 19 December. The last column subtracts Public from Private. Each split contains 298 papers.

| File | Kaggle ID | Kept | Public | Private | Change |
|---|---:|---:|---:|---:|---:|
| [AVG5S](reports/submissions/2026-12-14-avg5s-s42.csv) | `59823361` | 346 | 0.67189 | 0.64451 | -0.02738 |
| [Science](reports/submissions/2026-12-14-avg5s-science-s42.csv) | `59835117` | 346 | 0.67384 | 0.64747 | -0.02637 |
| [Blend](reports/submissions/2026-12-13-blend-avg3-pkgv2-s42.csv) | `59784272` | 340 | 0.67286 | 0.64143 | -0.03143 |

**What determined the result.** Kaggle uses the highest Private score among the selected files. Science earned the team 0.64747 and ninth place. The three Private scores were 0.02637 to 0.03143 lower than their Public counterparts. The files stayed fixed while the papers used for scoring changed. Aggregate scores alone cannot tell us whether the difference came from relevance, coverage or a change in the mix of papers.

**Why the order changed.** Science scored 0.6164 on the labelled pool, behind AVG5S (0.6196) and Blend (0.6185). On the test set, Science and AVG5S retained 331 papers in common, with identical top 50 lists and 15 distinct papers each. Both use the same gain model to order the papers they retain. Science changed the inclusion rule at the cutoff. Its Private advantage is evidence for that choice on this split. The comparison cannot establish a consistent advantage on new collections.

**Retrospective check.** The highest Public score in the [trial log](docs/public-observations.md) came from combining AVG5S and Package V2 before screening (`59835154`). It fell from 0.67619 on Public to 0.63861 on Private. Two other team uploads outside the final selection exceeded Science on Private. Submission `59245259` scored 0.65272 and `59243365` scored 0.64919. These scores became visible after selection. Neither counted toward the team result. The simulation in §5.2.6 covered a subset of the team's uploads, so it could not establish the best trio across all 139 valid files.

**File integrity.** Each of the three fresh downloads matched its tracked CSV and previously reproduced output byte for byte. Each file contains all 596 official IDs in template order. Recommended papers have distinct positive priorities in [1, 10]. The remaining rows have priority zero.

---

## 6. Conclusions, External Citations, and Future Directions

### 6.1 What the Evidence Supports

The largest change in the original pipeline comes from screening. On the labelled pool, ordering all papers improves the score by 0.0407 over recommending everything in ID order. Exclusion adds a further 0.0722. Title and venue features have stronger standalone predictive value than the abstract blocks we tested. Only the fine-tuned BGE-small extension met the stricter replication requirement with a large gain (§5.2.1). The selected trio met a later, weaker decision rule. Science produced the best official score among the three selected files. Its 0.00296 lead over AVG5S on Private is small relative to the variation seen across simulated splits. One split cannot establish how frequently Science would win on a new batch of papers.

### 6.2 Connection to the Reading Need

The selected lists spare the reader 250–256 of 596 papers. AVG5S recovered the most worthwhile papers during local evaluation. Blend offered the highest average discounted gain. Science changed the inclusion boundary while preserving the order of shared papers. Given the missed CAV and LICS papers, a practical interface should allow the reader to skim excluded items and restore papers of interest.

### 6.3 What May Generalize, and What Is Specific
- **Likely to generalize:** separating an exclusion score from an ordering score and calibrating the cutoff on the metric itself (any metric that trades relevance against coverage); label-flip tests for individual features and the full stack; a pseudo-test for changes that only touch test rows; choosing final submissions by the simulated expected maximum instead of the Public board.
- **Specific to this data:** one annotator's taste (answer set programming almost always read, much of `cav`/`lics` not), the id-ordered proceedings blocks behind the session features, and the front-matter rule.

### 6.4 Limitations and Next Steps
- **Weakest part.** `lics` and `cav`, where venue-aware cutoffs and models do not help, and the boundary between `Label = 1` and `Label = 2` (§5.3).
- **What helped and what did not.** Paper content, richer mining, newer off-the-shelf embedders and stacker or cutoff changes did not help (§5.2). A model of the annotator's title-level preferences did: the title encoder fine-tuned inside each fold is the only extension with a large, consistent gain under the pre-registered rule (§5.2.1).

  We used standard fine-tuning because the advantage of contrastive few-shot fine-tuning (SetFit) shrinks as labels grow (Tunstall et al., 2022), and we have about 500 labels per class. Further fine-tuned encoders, the step suggested by the text-and-table comparison of Shi et al. (2021), TabPFN and adaptive pre-training all failed the rule (Appendix A).
- **Limits of the evidence for F.** Most of it comes from the same pool as every other number here, and T2 shows that a confirmation on new seeds does not protect against that. On the early papers F's gain is positive in every venue but smaller than on the pool (§5.2.1). F has not been through the pseudo-test of §5.2.4, which needs the encoder fine-tuned again for every hidden quarter.

  From 2026-11-25 to 2026-12-12 a candidate therefore had to pass the corrected test at `0.05` divided by the number of configurations already measured on the pool and to show a positive gain on the early papers (`scripts/compare_runs.py --tested` and `scripts/early_rows_check.py`, both at commit `b9946fc`); F passes this stricter rule (corrected `p ≤ 0.0009` against `0.05 / 31`) and T2 does not. On 2026-12-13 the team relaxed the rule to a positive paired gain at all three seeds. Blend entered on 13 December. AVG5S and Science entered on 14 December under the paired set comparison (§5.2.5–5.2.6).
- **Uncertainty.** The standard deviation across simulated 298-paper splits is about 0.02. All three submissions share encoders and data, so combining them offers limited protection against a common error. Repeated Public observations are dependent and cannot establish generalization. Ranking grades depend on the eligible Private ranking under Rules §4.
- **Next steps.** Evaluate all three procedures on an untouched cohort, fitting every supervised stage and selecting the cutoff inside the training partition. Include a grouped-title audit, new-author tests and separate results for CAV and LICS. Ask the researcher to re-rate borderline examples to distinguish unstable preferences from model error.

### 6.5 External Resources and Citations (Competition Rule 7)
**Implementation sources.** We used [scikit-learn](https://scikit-learn.org/) for clustering, linear models and histogram boosting, [XGBoost](https://xgboost.readthedocs.io/) for regularized trees, and [PyTorch](https://pytorch.org/) with [Transformers](https://huggingface.co/docs/transformers/) to train the encoders. Package V2 also uses [LightGBM](https://lightgbm.readthedocs.io/), [CatBoost](https://catboost.ai/) and [mlxtend](https://rasbt.github.io/mlxtend/). See [uv.lock](uv.lock) and [train_all.sh](scripts/package_v2/train_all.sh) for the two environments.

**Pretrained models in the final set and the baseline** (the caches of the fine-tuned encoders store their revision):
- [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache-2.0) and [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) (Xiao et al., *C-Pack*, 2023; MIT): frozen title embeddings of every file; BGE-small is also fine-tuned in AVG3 and AVG5S (commit `5c38ec7`).
- [`intfloat/e5-large-v2`](https://huggingface.co/intfloat/e5-large-v2) (Wang et al., 2022; commit `f169b11`, MIT): frozen block of the final set.
- [`BAAI/bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5) (commit `a5beb1e`, MIT) and [`microsoft/deberta-v3-base`](https://huggingface.co/microsoft/deberta-v3-base) (He et al., ICLR 2023, [arXiv:2111.09543](https://arxiv.org/abs/2111.09543); revision `8ccc9b6`, MIT): fine-tuned in AVG3 and AVG5S.

The five-encoder stack in AVG5S and Science also fine-tunes the SPECTER2 and SciBERT checkpoints cited below on titles, separately from Package V2.

**Models used only in experiments** (Appendix A, which also tried `BAAI/bge-large-en-v1.5`; like SPECTER2 and SciBERT of §5.2.5 it is listed below): [`thenlper/gte-large`](https://huggingface.co/thenlper/gte-large) and `gte-small` (Li et al., 2023), `intfloat/e5-small-v2`, `all-MiniLM-L12-v2`, [`Qwen3-Embedding`](https://huggingface.co/Qwen/Qwen3-Embedding-4B) 0.6B and 4B (Zhang et al., 2025, [arXiv:2506.05176](https://arxiv.org/abs/2506.05176); Apache-2.0), and [`TabPFN v2`](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) (Hollmann et al., Nature 637, 2025).

**Models used in Package V2**, and through it in the blend of the final set (§5.2.5): [`allenai/specter2_base`](https://huggingface.co/allenai/specter2_base) (commit `3447645`, Apache-2.0), [`allenai/scibert_scivocab_uncased`](https://huggingface.co/allenai/scibert_scivocab_uncased) (commit `24f92d3`; its model card states no licence, the authors' [code repository](https://github.com/allenai/scibert) is Apache-2.0), [`WhereIsAI/UAE-Large-V1`](https://huggingface.co/WhereIsAI/UAE-Large-V1) (commit `9c9b2c9`, MIT), `BAAI/bge-large-en-v1.5` (commit `d4aa690`, MIT) and `intfloat/e5-large-v2` (commit `f169b11`, MIT).

**External data.** Used in experiments, in the deselected file `58546335` and in the observation uploads `59131515` and `59478260` (R50, abstracts as encoder input): abstracts, TLDRs, fields of study, topics and SPECTER2 vectors (Singh et al., 2023) retrieved by DOI on 2026-11-19 from the [Semantic Scholar Academic Graph](https://api.semanticscholar.org/api-docs/graph) (Kinney et al., 2023), [OpenAlex](https://docs.openalex.org) (Priem et al., 2022; CC0) and [Crossref](https://api.crossref.org); paper titles of the [DBLP](https://dblp.org) XML dump for unlabelled pre-training. For this data only DOIs or paper ids were sent, no titles or labels. Used in the blend of the final set (`59784272`) and in trials `59750721` and `59835154`. Package V2 retrieved its own metadata from OpenAlex and Crossref; papers not matched by DOI in OpenAlex were looked up in Crossref by title, so their titles were sent, but no labels.

**Methods:**
- R. Agrawal and R. Srikant (1994). [Fast Algorithms for Mining Association Rules](https://www.vldb.org/conf/1994/P487.PDF). *VLDB*, pp. 487–499.
- B. Liu, W. Hsu and Y. Ma (1998). Integrating Classification and Association Rule Mining. *KDD*, pp. 80–86.
- R. J. Bayardo Jr., R. Agrawal and D. Gunopulos (1999). [Constraint-Based Rule Mining in Large, Dense Databases](https://bayardo.org/ps/icde99.pdf). *ICDE*, pp. 188–197.
- C. Nadeau and Y. Bengio (2003). [Inference for the Generalization Error](https://doi.org/10.1023/A:1024068626366). *Machine Learning*, 52, pp. 239–281.
- R. R. Bouckaert and E. Frank (2004). [Evaluating the Replicability of Significance Tests for Comparing Learning Algorithms](https://ml.cms.waikato.ac.nz/publications/2004/bouckaert-frank.pdf). *PAKDD*, pp. 3–12. [DOI 10.1007/978-3-540-24775-3_3](https://doi.org/10.1007/978-3-540-24775-3_3).
- Thresholds for F-type metrics: Z. C. Lipton, C. Elkan and B. Narayanaswamy, ECML PKDD 2014 ([arXiv:1402.1892](https://arxiv.org/abs/1402.1892)).
- Domain-specific feature copies: H. Daumé III, ACL 2007 ([arXiv:0907.1815](https://arxiv.org/abs/0907.1815)).
- Ranking objectives: C. J. C. Burges, *From RankNet to LambdaRank to LambdaMART*, MSR-TR-2010-82 (2010).
- Overtuning: L. Schneider, B. Bischl and M. Feurer, AutoML 2025 ([arXiv:2506.19540](https://arxiv.org/abs/2506.19540)).
- Rating noise: K. Jasberg and S. Sizov, *The Magic Barrier Revisited* ([arXiv:1704.05841](https://arxiv.org/abs/1704.05841)).
- Few-shot fine-tuning: L. Tunstall et al., *SetFit* ([arXiv:2209.11055](https://arxiv.org/abs/2209.11055)); fine-tuned text encoders with tabular models: X. Shi et al., NeurIPS 2021 ([arXiv:2111.02705](https://arxiv.org/abs/2111.02705)); pre-training on the task's own text: S. Gururangan et al., 2020.
- Ensembles of fine-tuned models: S. Pineda Arango et al. ([arXiv:2410.19889](https://arxiv.org/abs/2410.19889)); B. Pecher et al. ([arXiv:2406.12471](https://arxiv.org/abs/2406.12471)).
- LLMs versus embeddings: *The Embedder's Dilemma* ([arXiv:2608.12875](https://arxiv.org/abs/2608.12875)).

---

## Appendix A. Candidates Measured After v4

Protocol of §5.1 on `id >= 713`. Δ columns are differences to the stated reference at the same seeds: one value is the mean over seeds 42 / 43 / 44, three values are the seeds in that order, and "(42)" marks a candidate stopped at seed 42 by its pre-registered rule. `p` is the corrected resampled t-test on the per-fold AUC differences. "Early" is the AUC difference on the 713 training papers outside the pool. From 2026-11-25 the significance level is `0.05` divided by the number of configurations already measured. The git tag `archive/full-experiments` keeps the full report with the per-seed tables and the code that still existed on 2026-12-12. Candidates whose code had been removed before (F2, F3, P, V1–V4 and the itemset and topic features, among others) are documented there but cannot be rerun.

| Candidate | ΔAUC(y>1) | ΔPriv-298 | Corrected `p` | Early | Decision |
| :--- | :---: | :---: | :---: | :---: | :--- |
| ***Reference: v4*** | | | | | |
| gte-large / bge-large, titles | `+0.0032` / `+0.0046` | `+0.0017` / `+0.0020` | — | — | reject |
| **e5-large, titles** | `+0.0083` | `+0.0029` | `0.03` (42) | `+0.0108 ± 0.0044` | below the rule; block of the final set |
| Qwen3-Embedding 0.6B / 4B | `+0.0049` / `+0.0067` | `+0.0016` / `+0.0016` | — | — | reject |
| e5-large + Qwen3 0.6B / 4B | `+0.0101` / `+0.0106` | `+0.0044` / `+0.0043` | 4B: `0.007 / 0.041 / 0.078` | — | reject (AUC below `+0.010` in one seed) |
| **T2: e5-large + Qwen3-4B, regularisation tuned in fold** | `+0.0139 / +0.0121 / +0.0135` | `+0.0096 / +0.0055 / +0.0063` | `0.003 / 0.018 / 0.036` | `−0.0002 ± 0.0034` (vs e5-large) | met the rule; deselected, not replicated |
| T2 on unused seeds 45 / 46 / 47 | `+0.0123 / +0.0118 / +0.0129` | `+0.0083 / +0.0067 / +0.0077` | `0.002 / 0.003 / 0.003` | — | rule met again |
| v4 with its Level-1 constants tuned in fold | `+0.0000` | `+0.0008` | `≥ 0.53` | — | no change |
| Abstract / TLDR / SPECTER2 block | `+0.0023` / `+0.0006` / `−0.0001` | `+0.0023` / `−0.0001` / `−0.0003` | — | — | reject |
| OpenAlex topics + fields of study | `−0.0008` | `−0.0006` | — | — | reject |
| e5-large + abstract + TLDR + SPECTER2 | `+0.0077` | `+0.0039` | — | — | reject; hedge until 2026-12-04 |
| 1–3-itemset rules / title-only topics, as features | `+0.0008` / `−0.0003` | `−0.0008` / `+0.0003` | — | — | reject (§5.2.3) |
| Both itemset rules and topics | `+0.0003` | `0.0000` | — | — | reject |
| ***Reference: e5-large configuration*** | | | | | |
| **F: BGE-small fine-tuned in fold** | `+0.0181 / +0.0193 / +0.0190` | `+0.0057 / +0.0091 / +0.0079` | `0.0009 / 0.0005 / 0.0002` | `+0.0065 ± 0.0051` | met the rule, replaced on 14 December |
| F on unused seeds 48 / 49 / 50 | `+0.0181 / +0.0191 / +0.0200` | `+0.0098 / +0.0094 / +0.0096` | `0.00001 / 0.0002 / 0.0001` | — | confirmed |
| ***Reference: F*** | | | | | |
| F2: adds fine-tuned bge-base | `+0.0033` | `+0.0017` | `0.12 / 0.049 / 0.050` | `−0.0013 ± 0.0025` | reject |
| F3: F2 + three more fine-tuned encoders | `+0.0065` | `+0.0035` | `0.008 / 0.029 / 0.012` | `−0.0045 ± 0.0029` | reject |
| P: TabPFN v2 in place of HistGBDT | `+0.0012` | `+0.0006` | `0.34 / 0.040 / 0.062` | `+0.0014 ± 0.0011` | reject |
| V1: fine-tuning on `"VENUE: title"` | `−0.0005` | `+0.0006` | `0.92 / 0.33 / 0.088` | `+0.0005 ± 0.0022` | reject |
| V2: Level-1 TabPFN block | `+0.0012` | `+0.0006` | `0.75 / 0.46 / 0.44` | `−0.0002 ± 0.0016` | reject |
| V3: adds fine-tuned DeBERTa-v3 | `+0.0039` | `+0.0019` | `0.16 / 0.10 / 0.064` | `−0.0012 ± 0.0025` | reject |
| V4: content score of the preceding paper | `+0.0005` | `−0.0001` | `0.83 / 0.68 / 0.32` | `+0.0009 ± 0.0011` | reject |
| bge-base in place of BGE-small | `+0.0005 / −0.0004 / −0.0001` | `+0.0016 / +0.0019 / +0.0013` | `≥ 0.86` | — | reject |
| DeBERTa-v3 in place of BGE-small | `−0.0024 / −0.0023 / −0.0035` | `+0.0017 / +0.0005 / −0.0005` | `≥ 0.08` | — | reject |
| **AVG3: mean of the three fine-tuned encoders** | `+0.0045 / +0.0034 / +0.0056` | `+0.0030 / +0.0018 / +0.0018` | `0.068 / 0.166 / 0.004` | `−0.0025 / +0.0043 / −0.0004` | entered under the reserve-cohort rule (Appendix D), now part of Blend |
| Pre-training on the 3,090 competition titles | `−0.0013 / −0.0009 / −0.0020` | `+0.0009 / +0.0020 / −0.0028` | `≥ 0.44` | — | reject |
| Pre-training on 19,497 DBLP and competition titles | `+0.0002 / +0.0001 / +0.0004` | `+0.0044 / −0.0004 / 0.0000` | `≥ 0.89` | — | reject |
| R55: list length by the expected metric | `0.0000` | `−0.0002 / −0.0001 / +0.0005` | `0.854 / 0.679 / 0.687` (on score) | — | reject |
| K1 / K2 / K3: k-NN weights / DOI blocks / Qwen3-4B | `+0.0014` / `−0.0013` / `+0.0015` (42) | `+0.0013` / `+0.0009` / `+0.0027` (42) | — | — | reject |
| R42: rated neighbours as encoder input | `0.0000` (42) | `−0.0003` (42) | `0.990` | — | reject |
| R43: more weight near the cutoff in Level-2 | `−0.0011` (42) | `+0.0008` (42) | `0.164` | — | reject |
| R45: within-venue pairwise loss | `−0.0017` (42) | `−0.0013` (42) | `0.416` | — | reject |
| R46: contribution markers from abstracts | `−0.0004` (42) | `+0.0001` (42) | `0.196` | — | reject |
| R47: quadratic ridge on e5-large | `+0.0001` (42) | `−0.0003` (42) | `0.489` | — | reject |
| R48: venue-year, volume and author correction | `−0.0004` (42) | `+0.0001` (42) | `0.487` | — | reject |
| R49: linear probe before fine-tuning | `−0.0107` (42) | `+0.0004` (42) | `0.008` | — | reject |
| R50: fine-tuning on title and abstract | `−0.0090` (42) | `−0.0014` (42) | `0.006` | — | reject |
| R51: Qwen3-0.6B, last seven layers trained | `−0.0080` (42) | `−0.0011` (42) | `0.160` | — | reject |
| R52 / R53: venue-weighted loss / binary head | `−0.0005` / `−0.0010` (42) | `0.0000` / `−0.0009` (42) | `0.213` / `0.331` | — | reject |
| R54: mean of F at three seeds | `+0.0001` (42) | `+0.0007` (42) | `0.897` | — | reject |
| **Blend of AVG3 and Package V2** (§5.2.5; reference AVG3) | — | `+0.0017 / +0.0012 / +0.0017` | — | — | below the rule; **final set** by team decision |
| **AVG5S** (§5.2.6, reference F) | `+0.0097 / +0.0081 / +0.0097` | `+0.0062 / +0.0041 / +0.0049` | `0.00342 / 0.00191 / 0.00243` | — | **final set** by paired comparison |
| **Science** (§5.2.6, reference F) | `+0.00874 / +0.00749 / +0.01021` | `+0.00302 / +0.00278 / +0.00107` | — | — | **final set** by paired comparison |
| R56: e5-large fine-tuned in place of BGE-small | `−0.0032` (42) | `+0.0006` (42) | `0.397` | — | reject |

*R44 (Level-2 refitted on all training rows) was judged on two outer holdouts, where it changed the score by `−0.0003` and `−0.0021`. Seven Level-2 or list-level variants without a switch stayed between `−0.0019` and `+0.0008`: XGBoost `rank:ndcg` and `rank:pairwise`, ordinal and hurdle expected gain, seed bagging, seed or model averaging, and a per-batch list length.*

**Leave-one-group-out ablation of v4 (§5.2).** Each group is removed from the Level-2 input and the Level-2 learners are refitted on the same folds. Per-fold values at seed 42: `reports/tables/ablation_folds.csv`.

| Group removed from Level-2 | Cols | ΔAUC(y>1), seeds 42 / 43 / 44 | Corrected `p` | ΔPriv-298, mean |
| :--- | :---: | :---: | :---: | :---: |
| venue, venue-year, volume, id-neighbour, sub-venue, chapter encodings | 14 | `−0.0062 / −0.0071 / −0.0051` | `0.005 / 0.006 / 0.11` | `−0.0061` |
| title embeddings (Level-1 block + k-NN) | 13 | `−0.0026 / −0.0020 / −0.0023` | `0.23 / 0.19 / 0.45` | `−0.0059` |
| authors and co-authors | 8 | `−0.0017 / −0.0029 / −0.0022` | `0.32 / 0.18 / 0.47` | `−0.0023` |
| static metadata | 8 | `−0.0004 / −0.0003 / −0.0012` | `0.89 / 0.96 / 0.24` | `−0.0017` |
| clusters (Pillar 2) | 6 | `−0.0002 / −0.0010 / −0.0004` | `0.80 / 0.12 / 0.55` | `−0.0017` |
| association rules (Pillar 1) | 4 | `−0.0005 / 0.0000 / −0.0006` | `0.65 / 0.91 / 0.44` | `−0.0012` |
| TF-IDF (Level-1 block + k-NN) | 13 | `−0.0002 / −0.0002 / +0.0003` | `0.89 / 0.71 / 0.65` | `−0.0019` |
| joint TF-IDF + embedding block | 2 | `+0.0012 / −0.0003 / −0.0007` | `0.62 / 0.79 / 0.89` | `−0.0003` |

## Appendix B. Model card for the v4 reference and final variants

This card describes v4, the report baseline. Each selected procedure adds the e5-large title block. AVG5S and Science share a five-encoder stack and use different screening scores (§5.2.6). Blend combines the percentile ranks of AVG3 and Package V2, which also uses external metadata (§5.2.5). Intended use and limits remain the same.

| Item | Content |
| :--- | :--- |
| **v4 model** | Two-level stacking (§4.3): Level-1 ordinal `LogisticRegression` + `Ridge` on title TF-IDF, on MiniLM/BGE title embeddings and on both together; Level-2 `HistGradientBoosting`, `XGBoost` and a linear stacker on 68 meta-features; exclusion cutoff calibrated on the metric (`beta = 0.5`, keep `56%`, §4.4). CPU only, about 105 s per run on an Apple M1 Pro. |
| **Intended use** | Ordering and trimming this reader’s queue in KR, LPNMR, LICS and CAV. AVG5S and Science use competition metadata. Blend also uses external metadata through Package V2. |
| **Final procedures** | AVG5S and Science use 85 features. Blend uses the 85-feature AVG3 branch and Package V2. See §4.5 for how priorities are produced, §5.3 for comparable errors and §5.5 for the exact files. |
| **Limitations** | Ratings capture one researcher’s interests. They cannot establish scientific quality or relevance for other readers. All three methods miss worthwhile papers, mostly in LICS and CAV. |
| **Training data** | `train.csv`: 2,494 papers rated 1–5 by one annotator, 2016–2026 (only ICLP and the most recent KR papers below `id = 713`); scored pool `id >= 713` (1,781 papers, `59.4%` worthwhile). Known label noise: two duplicated papers carry different labels (§2.1). |
| **v4 evaluation** | 3×5 repeated CV on the pool (§5.1): metric `0.6046` (`Q = 0.508`, `R = 0.746`), simulated 298-paper splits `0.6186 ± 0.0209` (`0.6166` with the cutoff nested), end-to-end pseudo-test `0.6109 ± 0.0104`, `AUC(y>1) = 0.804`. Public leaderboard `0.600`–`0.669` for our uploads to 2026-12-03, each a single 298-paper draw. |
| **v4 by group** | `AUC(y>1)` `0.90` (`lpnmr`), `0.85` (`kr`), `0.79` (`cav`), `0.72` (`lics`); `lics` and `cav` hold 249 of the 269 worthwhile papers that are excluded. A venue-specific cutoff or venue-specific models do not close the gap (§5.3). |
| **Considerations** | A personal-preference model built from public bibliographic records; the default pipeline sends nothing to external services (external metadata is used by the blend `59784272`, the deselected file `58546335` and the observation uploads `59131515`, `59478260`, `59750721` and `59835154`, §6.5). An exclusion error hides a paper from the reader, so the excluded list is worth a periodic skim. |
| **Maintenance** | Refit when the reader rates new papers; re-check the keep ratio, which follows the worthwhile rate (§5.2.2), and the per-venue diagnostics (`scripts/subgroup_diagnostics.py`). The main environment is pinned in `uv.lock`. For byte-level reproduction on the reference machine, AVG5S and Science use two threads for OpenMP, OpenBLAS and Accelerate. Blend and v4 use the defaults (README §3–4). |

## Appendix C. Validation Audits (§5.1)

- **Sensitivity of the hand-set choices.** Halving and doubling each hand-set group (Level-1 `C`/`alpha`, GBM capacity and regularisation, linear stacker strength, embedding scale), equal blend weights, and weights `0.5` / `1.0` for `id < 713` give 13 variants, all within `0.003` of v4 on mean `AUC(y>1)` and mean Priv-298 over three seeds. The check was registered as descriptive and no variant was adopted. Tuning on a noisy score risks "overtuning" (Schneider et al., 2025); the acceptance rule fixed before each extension and the freeze at v4 limit it.
- **Indirect label dependency.** Level-2 trains on meta-features from other folds, whose Level-1 fits could see the evaluation fold's labels; flipping those labels on synthetic data changes the predictions of the same rows. On all 15 folds of F, the historical estimate is above a strictly nested one by `0.0038` AUC (`0.82790` against `0.82406`) and `0.0020` Priv-298 (`0.62614` against `0.62412`).
- **Strict outer holdouts.** `scripts/outer_validation.py` removes 596 pool papers before any label-dependent feature, fit or cutoff choice. F's historical predictions scored `+0.00954` and `+0.00269` above the strict ones on two cohorts; this also reflects training size and prediction averaging.
- **Deployment of the cutoff.** Applying the cutoff to each simulated 596-paper list, as on `Test.csv`, instead of the whole pool changes about 3.8 membership decisions per scored half and lowers the mean score by `0.0005`–`0.0011`. CSV rounding and ties left all 600 simulated scores unchanged.

## Appendix D. Historical Holdout Evidence for the December 4 Selection (§5.2.2)

The F and AVG3 configurations are at `86bc65b`, the others at `archive/full-experiments`. This experiment predates the current trio. Each configuration was refitted, with its encoders and its cutoff, on the training papers outside the cohort, and all were scored on the same 200 paired draws of 298 papers.

| Cohort of 596 pool papers | F | F at keep 0.64 | e5-large + external | AVG3 | Mean best of three |
|---|---:|---:|---:|---:|---:|
| Seed 42, current set of 2026-11-25 | `0.6238` | `0.6232` | `0.6081` | — | `0.6260` |
| Seed 20261129, same set | `0.6196` | `0.6129` | `0.6040` | — | `0.6199` |
| Reserve 2026-11-30, same set | `0.6325` | `0.6209` | `0.6228` | — | `0.6327` |
| Reserve 2026-11-30, AVG3 in place of e5-large + external | `0.6325` | `0.6209` | — | `0.6367` | `0.6369` |

The rule for AVG3 was written before the reserve cohort was run: AVG3 enters only if the new set's mean best-of-three exceeds the current one's and AVG3's own mean is at least F's. Both held (`+0.0043`, paired SD `0.0034`, better on 171 of 200 draws; `+0.0042` over F). Four limits apply. AVG3 was designed after the Public scores of its bge-base and DeBERTa-v3 parts had been seen, and an earlier proposal to select it was withdrawn partly for that reason; the reserve check was registered afterwards. The first two cohorts share 196 papers, and repeated draws measure variation within a cohort, not between cohorts. The rule compares procedures recalibrated on the cohort (AVG3 there: `beta = 0.25`, `keep = 0.56`), not the submitted files. The reserve papers belong to the pool, so their labels took part in the screens that nominated AVG3: the result partly repeats the pool evidence rather than replicating it on new papers.

**What the Public board added.** Over the 27 observation uploads of 2026-11-29 to 2026-12-08 the Public score ranges from `0.64808` to `0.66869`, median `0.66410`; nine lie above F, including F itself at two other seeds. Across 15 F-family files it has sd `0.0020`, and the highest lies `2.1` sd above the mean, close to the `≈ 1.7` sd expected for the best of 15 random draws. A higher Public score after a failed screen is what noise produces, so none of these scores changed the final set.
