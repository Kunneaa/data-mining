# Public-observation uploads (from 2026-11-29)

The final (Private) set and the frozen submissions are listed in [README §4](../README.md#4-reproduce-the-three-final-submissions). This page records trial uploads and their Public scores.

From 2026-11-29 to 2026-12-08, the remaining daily quota was used for files that failed the acceptance rule or were never screened, uploaded in an order fixed before any of their scores was seen (`~/Backups/data-mining/kaggle-queue-2026-11-29/`, `…/kaggle-queue-2026-12-03/order.tsv`). From 2026-12-03 this is an exception, requested by the owner, to the repository rule of uploading only accepted candidates (`docs/dev-guide.md`): a detached runner uploaded three files per UTC day, skipped files already on Kaggle by the SHA-256 prefix in the description, and rebuilt a Public-versus-CV table (`scoreboard.md`) after each round. The detached runner was stopped on 2026-12-08 at the owner's request; the files still queued then were not uploaded.

- Kaggle marked every file `COMPLETE`. For queued uploads through 2026-12-07, the checksums match both the queue manifest and the downloaded files. The rows of 2026-12-08 were checked against the queue file and the upload receipt only (not downloaded back). The row of 2026-12-12 did not come from the queue: it was uploaded on its own, and its file is in `~/Backups/data-mining/blend-package-2026-12-12/`.
- The archived files of 2026-11-29 and 2026-11-30 are in `reports/submissions/` at the git tag `archive/full-experiments`; the other queued files stay in the local queue backup, except AVG3, committed to `reports/submissions/` on 2026-12-07 (README §4).
- The Public scores of the uploads of 2026-11-29 to 2026-12-08 did not change the final selection. The score of `59750721` (2026-12-12) was known when the blend was selected on 2026-12-13 (REPORT §5.2.5). Across the eight F-family files uploaded by 2026-12-02 they span 0.66357–0.66708 (mean 0.66498, sd 0.00116), and the 2026-12-01 leaderboard snapshot placed the team 15/35 at 0.66577 (rank 3: 0.67610).

**AVG5S trials, 2026-12-14 (GMT+7).** Before uploading, the team compared F + AVG5S + the original Blend against F + AVG3 + that same Blend. Replacing the standalone AVG3 increased the mean best-of-three score at all three seeds (42, 43, 44) in both simulations. The mean gains were 0.00122 at the natural label mix and 0.00158 at 65% worthwhile papers. The original corrected significance threshold was not met. The team uploaded seeds 42 and 43 separately. Both downloaded CSVs matched the originals byte for byte.

**Three further trials, 2026-12-14 (GMT+7).** Each candidate replaced F separately alongside AVG5S and the original Blend. All three increased the simulated mean best-of-three score at seeds 42, 43 and 44 in both scenarios. None outscored standalone AVG5S on average when evaluated individually. The team fixed the order before submitting the three seed 42 files. All three downloads matched their originals byte for byte. These trials left the Final selection unchanged.

| Uploaded | File | Variant | Kaggle ID | Public | SHA-256 |
|---|---|---|---:|---:|---|
| 2026-11-29 | `2026-11-29-k3-s42.csv` | K3 seed 42, F + Qwen | 59088212 | 0.66136 | `181edb123701f5bc51c2b94f3c724bb8df36bf3d1a25c7a3f9235f355e445703` |
| 2026-11-29 | `2026-11-29-v3-s44.csv` | V3 seed 44, F + DeBERTa | 59088216 | 0.66110 | `265817f841dc310973ed450cd7a6553f80eab4e167bc1c5b246a6fef53c64e68` |
| 2026-11-29 | `2026-11-29-k1-s42.csv` | K1 seed 42, k-NN calibrated F | 59088219 | 0.66357 | `7c3e001d912720d7c3768dea22554bf847ef56e755e5d650f8d852e4970af8a3` |
| 2026-11-30 | `2026-11-29-k2-s42.csv` | K2 seed 42, F + three DOI metadata blocks | 59131515 | 0.66374 | `25a42a8a71dfb6d33e01498f9159b6f8a496e3db93b775d158746cbdfcb31f9a` |
| 2026-11-30 | `2026-11-29-v1-s44.csv` | V1 seed 44, venue-prefixed fine-tuned title encoder | 59131561 | 0.65816 | `60e39de3e348d14979b70274fc25bb0120d8384accf874fcaa3a8a701695721b` |
| 2026-11-30 | `2026-11-29-v4-s44.csv` | V4 seed 44, F + preceding-paper content score | 59131630 | 0.66509 | `bc79410fffb5d6bfa40cb46461c70b309bdc373398854454bc6ef01bad860590` |
| 2026-12-01 | `2026-11-29-v2-s44.csv` | V2 seed 44, F + Level-1 TabPFN v2 | 59193514 | 0.65640 | `1d58281f02d8ce22fbd17082ef3018858dd8c596f067590dfb0f6199a37cdd92` |
| 2026-12-01 | `2026-11-29-f44-s44.csv` | F seed 44, keep 0.56 | 59193559 | 0.66577 | `cc0799e67c71735979156df7fcb59039383ab4515510402824413e09e45c0b26` |
| 2026-12-01 | `2026-11-29-replay-f43-s43.csv` | F seed 43, keep 0.56 | 59193607 | 0.66571 | `3d2a33b2eb25b983c25cfd6d93e702b4f8fe4749182ad73237865b5160cab9eb` |
| 2026-12-02 | `2026-11-29-replay-f2-s42.csv` | F2 seed 42, F + fine-tuned `bge-base` | 59244958 | 0.66708 | `dc021d8e694c6b3fa6a253c335add21ac8239ed8ec383f34466014114b59ed51` |
| 2026-12-02 | `2026-11-29-replay-f3-s42.csv` | F3 seed 42, F2 + three more fine-tuned encoders | 59245010 | 0.66470 | `02ad61097df9722fcdd242235b3dbf4a79397baafe42fe479506f39b0817b620` |
| 2026-12-02 | `2026-12-03-r42-s42.csv` | R42 seed 42 (failed screen) | 59272419 | 0.66448 | `8a957f376f076ec86dec925277f660b45236f980b3c3b9e22e3398577dffb121` |
| 2026-12-03 | `2026-12-03-f-bb-s42.csv` | F with fine-tuned `bge-base` in place of BGE-small, seed 42 (failed) | 59276255 | 0.66197 | `7f6e0b43aff9813da7a09c9399701cf9438352a9d29a5132dae53231067ae590` |
| 2026-12-03 | `2026-12-03-f-db-s42.csv` | F with fine-tuned DeBERTa-v3 in place of BGE-small, seed 42 (failed) | 59287617 | 0.66869 | `e3ce5767de501c963f30c1d3c7e78f2942393744946ac40eb1e344778aaf90d9` |
| 2026-12-03 | `2026-12-03-r43-s42.csv` | R43 seed 42 (failed screen) | 59287620 | 0.66410 | `8339d4df61945bef33c9a8dd94549342d36861d3ed56e6948d0295965eef7feb` |
| 2026-12-04 | `2026-12-03-f-avg3-s42.csv` | AVG3 seed 42, F with the mean of three fine-tuned encoders (failed pool screen; **final set** after the reserve-cohort rule) | **59323710** | **0.66310** | `d1b70e2c9e8fb602008ae47eae4af1a56f618487f106a083df1e77b0d2085c3d` |
| 2026-12-04 | `2026-12-03-f-tapt-s42.csv` | F with task-adaptive pre-trained BGE-small, seed 42 (failed) | 59323780 | 0.65288 | `cddb7556b94fc17d522ba7651fcfa7881f878e74a029a2a9749aeb4986d21b82` |
| 2026-12-04 | `2026-12-03-r45-s42.csv` | R45 seed 42 (failed screen) | 59323877 | 0.66574 | `58293742738e317683e43a3d857b3d7d53495bd34c4458cf11ca9e634784cbd0` |
| 2026-12-05 | `2026-12-03-f-bb-s43.csv` | F with fine-tuned `bge-base` in place of BGE-small, seed 43 (failed) | 59367601 | 0.66181 | `5b25d2f16bf64574b68e1cb9fc5f60083dbd25a010a6999954b4b57e50c67cd2` |
| 2026-12-05 | `2026-12-03-f-db-s43.csv` | F with fine-tuned DeBERTa-v3 in place of BGE-small, seed 43 (failed) | 59367648 | 0.66545 | `851a22bac67b6e8ad6113538a1d10974b407651cbd1f01a754b792527567c6da` |
| 2026-12-05 | `2026-12-03-r49-s42.csv` | R49 seed 42 (failed screen) | 59367693 | 0.66449 | `28f62716673102e0599d5b7da38cbc5a0460a289da364e186203db09f4e75a53` |
| 2026-12-07 | `2026-12-03-r50-s42.csv` | R50 seed 42 (failed screen) | 59478260 | 0.66748 | `972b70db6c3347a84ef83075148ebcb69dab18c735cd2580c2650638c8d5a99c` |
| 2026-12-07 | `2026-12-03-v1-s42.csv` | V1 seed 42 (failed screen) | 59478326 | 0.66324 | `0bd5f8183ea9ff937fc63684b1562b8c88de1689db16e672ac1a4a2dfc804cbe` |
| 2026-12-07 | `2026-12-03-f-ems-s42.csv` | R55 seed 42, F with the metric-expectation set size (`PAPER_PRIORITY_SELECT=ems`; failed screen) | 59478375 | 0.66253 | `9602034cf7592102d22d4558075d9a01e9e619df4ac5e26eec94a4d4b6257b34` |
| 2026-12-08 | `2026-12-03-ens-f-bb-db-s42.csv` | Mean of the exported priorities of F, F-BB and F-DB, seed 42 (never screened) | 59517132 | 0.66413 | `3931858a6531ff295f784cf732676b2543203416c9e69c5be21d50f6050a705f` |
| 2026-12-08 | `2026-12-03-r51-s42.csv` | R51 seed 42 (failed screen) | 59517198 | 0.64808 | `16fe02482e46aedff7a2da26971ea8508283db0599ad6ce9eb91fbdd21c73935` |
| 2026-12-08 | `2026-12-03-r53-s42.csv` | R53 seed 42 (failed screen) | 59517254 | 0.66613 | `ab6f9fe71be5df9024e4f6a789bcaa67ccd7b3d302f0cbe012becef8e1f217aa` |
| 2026-12-12 | `blend-avg3-pkgv2.csv` | Mean of the ranks of AVG3 and of a teammate's second pipeline (not screened before upload; the version with retrained models, `59784272`, is in the final set, REPORT §5.2.5) | 59750721 | 0.67257 | `d3d1a426e10d43a8fc7288f55485ef16fa50f32813f84c9caef1b245547cf75b` |
| 2026-12-14 | `2026-12-14-avg5s-s42.csv` | AVG5S, seed 42, AVG3 extended with SPECTER2 and SciBERT as a standalone model | 59823361 | 0.67189 | `eaaf1291d0d932b8b16c4434c7aa9d4aeb47fed534bab4deca9ff9885f1f1985` |
| 2026-12-14 | `2026-12-14-avg5s-s43.csv` | AVG5S, seed 43, same five encoders and protocol as seed 42 | 59823561 | 0.67070 | `2faebb8885a453f1e6afd5bec06d505b12df5ef3fc7041e493c4e06dc7951e23` |
| 2026-12-14 | `2026-12-14-avg5s-science-s42.csv` | AVG5S Science, seed 42, increased weight for SPECTER2 and SciBERT in screening | 59835117 | 0.67384 | `155309ab45f42cda07daf74927df0faf47a521388d8e36a84a869b42bdc7ec6e` |
| 2026-12-14 | `2026-12-14-avg5s-pkg-precut-s42.csv` | AVG5S and Package V2, seed 42, equal weights for each output before the cutoff | 59835154 | 0.67619 | `2c65a7d42e29a24e2a0c49f5091c7cd7869178626650be61b6d3b57b2bbb655b` |
| 2026-12-14 | `2026-12-14-avg5s-keep064-s42.csv` | AVG5S Keep64, seed 42, keep 64% of papers | 59835181 | 0.66949 | `54f055ee72d1aaec63fa327e4dda225ede546266f3ff5049feb2135ebd15cc80` |
