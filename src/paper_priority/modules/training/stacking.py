"""CV lặp 3x5, stacking hai tầng, hiệu chỉnh ngưỡng và xuất Submission.csv."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.model_selection import RepeatedStratifiedKFold

from paper_priority.modules.datasets import TARGET_MIN_ID
from paper_priority.modules.evaluation import cutoff_priority, keep_mask
from paper_priority.modules.featurize import (
    CROSS_FEATURE_NAMES,
    CrossMatrices,
    build_static_features,
    build_unsupervised_representations,
    compute_cross_features,
    compute_emb_knn_features,
    load_extra_embeddings,
    load_or_compute_title_embeddings,
)
from paper_priority.modules.modeling import Level1Params
from paper_priority.modules.reporting import (
    PoolPredictions,
    export_cluster_profiles,
    export_top_association_rules,
    generate_report_figures,
)
from paper_priority.shared.config import (
    ANALYSIS,
    ARTIFACTS_DIR,
    EXTRA_BLOCKS,
    FT_BLOCK,
    KEEP_OVERRIDE,
    PARTNER_BLEND,
    SEED,
    TABLES_DIR,
    TUNE_EXTRA_BLOCKS,
)
from paper_priority.shared.logger import get_logger

from .ablation import EKNN_DIM, L1_DIM, AblationSetup, RepeatMeta, feature_groups, run_analysis
from .calibration import calibrate, log_scores, validation_summary
from .embedding_blocks import BLOCK_DIM, embedding_block_features
from .finetuned_block import FT_BLOCK_DIM, finetuned_block_features
from .level1_cv import RepeatSplit, binary_ridge_worth, combine_ordinal, level1_oof
from .level2 import BLEND_WEIGHTS, LEVEL2_MODELS, fit_level2_fold
from .partner_blend import blend_with_partner
from .submission import build_submission, export_error_analysis, log_submission

log = get_logger(__name__)

N_SPLITS, N_REPEATS = 5, 3
CROSS_DIM = len(CROSS_FEATURE_NAMES)  # 39 cột chéo theo fold
# siêu tham số khối Level-1 (REPORT §4.3): TF-IDF, embedding MiniLM + BGE, joint TF-IDF + embedding
TFIDF_L1, EMB_L1, JOINT_L1 = (1.2, 2.5, 3.0), (0.6, 12.0, 15.0), (0.8, 4.0, 4.0)
JOINT_EMB_SCALE = 0.35
# khối dự đoán của encoder fine-tune trong fold (PAPER_PRIORITY_FT_BLOCK); rỗng khi công tắc tắt
FT_KEYS = [FT_BLOCK] if FT_BLOCK else []

FoldRows = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
Pair = tuple[np.ndarray, np.ndarray]  # (gain, worthwhile)


@dataclass(frozen=True)
class _Inputs:
    """Mọi thứ không đổi qua các lần lặp CV."""

    full: pd.DataFrame
    x_text: csr_matrix
    x_emb: np.ndarray
    x_joint: csr_matrix
    f_static: np.ndarray
    extra_embs: dict[str, np.ndarray]
    fold_rows: FoldRows


def _accumulate(acc: dict[str, Pair], name: str, pair: Pair, rows, scale: float) -> None:
    """acc[name][rows] += pair / scale."""
    acc[name][0][rows] += pair[0] / scale
    acc[name][1][rows] += pair[1] / scale


def _prepare_inputs(full: pd.DataFrame) -> tuple[_Inputs, dict, np.ndarray]:
    """Biểu diễn không giám sát, embedding, đặc trưng tĩnh; trả thêm `reps` và cờ frontmatter."""
    reps = build_unsupervised_representations(full)
    x_text = reps["X_text"]
    cross_mats = CrossMatrices.from_reps(reps)

    emb_minilm, emb_bge = load_or_compute_title_embeddings(full)
    x_emb = np.hstack([emb_minilm, emb_bge]).astype(np.float32)
    s_emb = 0.5 * (emb_minilm @ emb_minilm.T + emb_bge @ emb_bge.T)
    x_joint = hstack([x_text, csr_matrix(JOINT_EMB_SCALE * x_emb)]).tocsr()

    f_static, is_frontmatter = build_static_features(full)
    # khối embedding bổ sung (PAPER_PRIORITY_EXTRA_BLOCKS): mỗi khối 13 cột trong phần core
    extra_embs = {k: load_extra_embeddings(full, k) for k in EXTRA_BLOCKS}

    def fold_rows(ref: np.ndarray, ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """39 đặc trưng chéo + 7 k-NN embedding cho `ev`, chỉ dùng nhãn `ref`."""
        cross, _ = compute_cross_features(full, ref, ev, cross_mats)
        return cross, compute_emb_knn_features(full, ref, ev, s_emb)

    inputs = _Inputs(full, x_text, x_emb, x_joint, f_static, extra_embs, fold_rows)
    return inputs, reps, is_frontmatter


def _fold_feature_rows(inp: _Inputs, split: RepeatSplit) -> tuple[np.ndarray, np.ndarray]:
    """Đặc trưng chéo và k-NN embedding: OOF ở hàng train; hàng test tham chiếu toàn bộ train."""
    n_rows = len(inp.full)
    f_cross, f_eknn = np.zeros((n_rows, CROSS_DIM)), np.zeros((n_rows, EKNN_DIM))
    for ref, ev in split.fold_rows():
        f_cross[ev], f_eknn[ev] = inp.fold_rows(ref, ev)
    f_cross[split.test], f_eknn[split.test] = inp.fold_rows(split.train, split.test)
    return f_cross, f_eknn


def _meta_features(
    inp: _Inputs, split: RepeatSplit, rep_idx: int
) -> tuple[np.ndarray, dict[str, Pair]]:
    """Ma trận meta của một lần lặp CV và (gain, worthwhile) của từng trụ cột để chấm riêng."""
    full = inp.full
    tf_o, tf_g, tf_w = level1_oof(full, inp.x_text, split, Level1Params(*TFIDF_L1, SEED))
    em_o, em_g, em_w = level1_oof(full, inp.x_emb, split, Level1Params(*EMB_L1, SEED))
    jt_params = Level1Params(*JOINT_L1, SEED, fit_ordinal=False)
    _, jt_g, jt_w = level1_oof(full, inp.x_joint, split, jt_params, binary_ridge_worth)
    tf_comb, em_comb = combine_ordinal(tf_o, tf_g, tf_w), combine_ordinal(em_o, em_g, em_w)
    f_cross, f_eknn = _fold_feature_rows(inp, split)
    f_extra = {
        k: embedding_block_features(full, x_e, split, seed=SEED, tune=TUNE_EXTRA_BLOCKS)
        for k, x_e in inp.extra_embs.items()
    }
    ft_dir = Path(ARTIFACTS_DIR)
    f_ft = {
        k: finetuned_block_features(ft_dir / f"title_ft_{k}_s{SEED}.npz", full, split, rep_idx)
        for k in FT_KEYS
    }

    x_meta = np.column_stack(
        [
            tf_o,
            *tf_comb,
            em_o,
            *em_comb,
            jt_g,
            jt_w,
            f_cross,
            f_eknn,
            *f_extra.values(),
            *f_ft.values(),
            inp.f_static,
        ]
    )
    pillars = {
        "tf": tf_comb,
        "em": em_comb,
        "jt": (jt_g, jt_w),
        "rule": (f_cross[:, 3], f_cross[:, 3]),
        "clust": (f_cross[:, 4], f_cross[:, 5]),
        **{k: (f_blk[:, 4], f_blk[:, 5]) for k, f_blk in f_extra.items()},
        # khối fine-tune: gain kỳ vọng = TB của P(y > k), worthwhile = P(y > 1)
        **{k: (ords.mean(axis=1), ords[:, 0]) for k, ords in f_ft.items()},
    }
    return x_meta, pillars


def _level2_repeat(
    x_meta: np.ndarray,
    core_dim: int,
    full: pd.DataFrame,
    split: RepeatSplit,
    rep_idx: int,
    acc: dict[str, Pair],
) -> None:
    """Fit Level-2 trên từng fold; cộng OOF (chia số lần lặp) và dự đoán test (chia tổng số fold)."""
    for fi, (ref, ev) in enumerate(split.fold_rows()):
        preds = fit_level2_fold(
            x_meta, core_dim, full, ref, [ev, split.test], seed=SEED + rep_idx * 10 + fi
        )
        for name in LEVEL2_MODELS:
            ev_pair, test_pair = preds[name]
            _accumulate(acc, name, ev_pair, ev, N_REPEATS)
            _accumulate(acc, name, test_pair, split.test, N_SPLITS * N_REPEATS)


def _blend(acc: dict[str, Pair]) -> Pair:
    """Trộn cuối: khối joint + ba bộ học Level-2 theo BLEND_WEIGHTS (cùng thứ tự cộng như bản nộp)."""
    names = ("jt", *LEVEL2_MODELS)
    out = []
    for part in (0, 1):
        total = BLEND_WEIGHTS[names[0]] * acc[names[0]][part]
        for name in names[1:]:
            total = total + BLEND_WEIGHTS[name] * acc[name][part]
        out.append(total)
    return out[0], out[1]


def _run_repeats(
    inp: _Inputs, train_idx: np.ndarray, test_idx: np.ndarray
) -> tuple[dict[str, Pair], list[RepeatMeta], int]:
    """CV lặp 3x5: (gain, worthwhile) TB qua các lần lặp của từng trụ cột và bộ học Level-2, đầu vào
    Level-2 từng lần lặp (khi PAPER_PRIORITY_ANALYSIS) và số cột core của ma trận meta."""
    strat_key = (
        inp.full.loc[train_idx, "venue"]
        + "_"
        + inp.full.loc[train_idx, "Label"].astype(int).astype(str)
    )
    folds_all = list(
        RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(
            train_idx, strat_key
        )
    )
    # 14 cột Level-1 + 39 chéo + 7 k-NN (+13 mỗi khối bổ sung, +4 khối fine-tune) cho Linear Stacker
    core_dim = L1_DIM + CROSS_DIM + EKNN_DIM + BLOCK_DIM * len(inp.extra_embs)
    core_dim += FT_BLOCK_DIM * len(FT_KEYS)
    acc_names = ("tf", "em", "jt", "rule", "clust", *inp.extra_embs, *FT_KEYS, *LEVEL2_MODELS)
    acc: dict[str, Pair] = {
        k: (np.zeros(len(inp.full)), np.zeros(len(inp.full))) for k in acc_names
    }
    repeat_meta: list[RepeatMeta] = []  # chỉ giữ khi PAPER_PRIORITY_ANALYSIS (ablation theo nhóm)
    for rep_idx in range(N_REPEATS):
        split = RepeatSplit(
            folds_all[rep_idx * N_SPLITS : (rep_idx + 1) * N_SPLITS], train_idx, test_idx
        )
        x_meta, pillars = _meta_features(inp, split, rep_idx)
        if ANALYSIS:
            repeat_meta.append(RepeatMeta(x_meta, *pillars["jt"], list(split.folds)))
        _level2_repeat(x_meta, core_dim, inp.full, split, rep_idx, acc)
        for name, pair in pillars.items():
            _accumulate(acc, name, pair, slice(None), N_REPEATS)

    return acc, repeat_meta, core_dim


def run_cv_and_predict(full: pd.DataFrame, sub_df: pd.DataFrame) -> None:
    """Run 3x5 repeated stratified CV, score historical OOF on id>=713, and export Submission.csv."""
    t0 = time.time()
    tables_dir, artifacts_dir = Path(TABLES_DIR), Path(ARTIFACTS_DIR)
    tables_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    inp, reps, is_frontmatter = _prepare_inputs(full)
    train_idx = np.where(full["is_test"] == 0)[0]
    pool_idx = np.where((full["is_test"] == 0) & (full["id"] >= TARGET_MIN_ID))[0]
    test_idx = np.where(full["is_test"] == 1)[0]

    rules_df = export_top_association_rules(
        full,
        reps["X_trans"],
        reps["trans_item_names"],
        train_idx,
        str(tables_dir / "association_rules.csv"),
    )
    cluster_df = export_cluster_profiles(
        full, reps["vec_word"], reps["x_word"], str(tables_dir / "cluster_profiles.csv")
    )

    acc, repeat_meta, core_dim = _run_repeats(inp, train_idx, test_idx)
    ens_g, ens_w = _blend(acc)

    # Đánh giá và chọn ngưỡng chỉ trên pool id >= 713
    pool, scores = calibrate(full, pool_idx, is_frontmatter[pool_idx], (ens_g, ens_w))
    g_val, w_val = ens_g[pool_idx], ens_w[pool_idx]
    acc_pool = {k: (g[pool_idx], w[pool_idx]) for k, (g, w) in acc.items()}
    block_keys = [*inp.extra_embs, *FT_KEYS]
    summary_df = validation_summary(pool, acc_pool, (g_val, w_val), block_keys)
    if KEEP_OVERRIDE is not None:  # số log ở đúng keep đã ghi đè
        fin = summary_df.set_index("model").loc["Final_Ensemble_Calibrated"]
        scores["full"] = (fin["val_score_raw"], fin["val_Q"], fin["val_R"])
        scores["sim"] = (fin["priv_298_mean"], fin["priv_298_std"])
    summary_df.to_csv(tables_dir / "validation_summary.csv", index=False)

    kept_val = keep_mask(g_val, w_val, pool.is_fm, pool.beta, pool.keep)
    export_error_analysis(
        full, pool_idx, (g_val, w_val), kept_val, tables_dir / "error_analysis.csv"
    )
    pool_preds = PoolPredictions(pool.y, pool.ids, g_val, w_val, pool.is_fm, pool.beta, pool.keep)
    generate_report_figures(full, pool_preds, summary_df, cluster_df, rules_df)
    if ANALYSIS:
        setup = AblationSetup(
            full, train_idx, pool_idx, core_dim, is_frontmatter, (pool.beta, pool.keep)
        )
        groups = feature_groups(list(inp.extra_embs), FT_KEYS)
        run_analysis(setup, repeat_meta, (ens_g, ens_w), groups, str(tables_dir))

    front_t = is_frontmatter[test_idx]
    kept_t = keep_mask(ens_g[test_idx], ens_w[test_idx], front_t, pool.beta, pool.keep)
    sub_out = build_submission(sub_df, full.loc[test_idx, "id"].values, ens_g[test_idx], kept_t)
    if PARTNER_BLEND:  # trộn hạng với Package V2; mặc định tắt
        sub_out = blend_with_partner(
            sub_out,
            full.loc[train_idx].set_index("id")["Label"],
            pd.Series(cutoff_priority(g_val, w_val, pool.is_fm, pool.beta, pool.keep), pool.ids),
            artifacts_dir / f"{PARTNER_BLEND}_preds.npz",
        )
    sub_path = artifacts_dir / "submission.csv"
    sub_out.to_csv(sub_path, index=False)

    log_scores(scores, pool, time.time() - t0)
    log.info("\n--- Historical OOF Ablation Summary (id >= 713, 3x5 Repeated CV) ---")
    log.info(summary_df.to_string(index=False))
    log_submission(sub_out, sub_path, int(front_t.sum()))
    log.info("=" * 72)
