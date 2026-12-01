"""Đặc trưng phụ thuộc nhãn tính trong từng fold (luật kết hợp, cụm, k-NN, đồng tác giả, venue/phiên)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

# tên 39 cột của compute_cross_features, đúng thứ tự cột (nhóm theo tiền tố: training/ablation.py)
CROSS_FEATURE_NAMES = (
    "rule_pos_score",
    "rule_high_score",
    "rule_neg_score",
    "rule_mean_gain",
    "km12_gain",
    "km12_worth",
    "km25_gain",
    "km25_worth",
    "agg15_gain",
    "agg15_worth",
    "sim_lbl1",
    "sim_lbl2",
    "sim_lbl3",
    "sim_lbl4",
    "sim_lbl5",
    "knn_text_gain",
    "knn_text_worth",
    "auth_mean_gain",
    "auth_mean_worth",
    "auth_log_cnt",
    "coauth_gain",
    "coauth_worth",
    "num_authors",
    "venue_gain",
    "venue_worth",
    "vy_gain",
    "vy_worth",
    "doi_vol_gain",
    "doi_vol_worth",
    "id_knn_g2",
    "id_knn_w2",
    "id_knn_g8",
    "id_knn_w8",
    "subvenue_gain",
    "subvenue_worth",
    "norm_auth_gain",
    "norm_auth_worth",
    "doi_chap_knn_gain",
    "doi_chap_knn_worth",
)


@dataclass(frozen=True)
class CrossMatrices:
    """Biểu diễn không nhãn cho đặc trưng chéo: giao dịch luật kết hợp, cosine TF-IDF, ma trận
    bài–tác giả (thô và chuẩn hoá tên) và đồ thị đồng tác giả (khoá trong build_unsupervised_representations)."""

    x_trans: csr_matrix
    s_text: np.ndarray
    a_mat: csr_matrix
    a_norm: csr_matrix
    c_mat: csr_matrix

    @classmethod
    def from_reps(cls, reps: dict) -> "CrossMatrices":
        return cls(reps["X_trans"], reps["S_text"], reps["A_mat"], reps["A_norm"], reps["C_mat"])


@dataclass(frozen=True)
class _Fold:
    """Nhãn của một fold: chỉ hàng `ref_idx` mang nhãn, mọi hàng khác coi như chưa biết (= 0)."""

    ref_idx: np.ndarray
    eval_idx: np.ndarray
    ref_df: pd.DataFrame
    ev_df: pd.DataFrame
    known: np.ndarray  # 1.0 ở hàng tham chiếu
    gains: np.ndarray
    highs: np.ndarray
    negs: np.ndarray
    worths: np.ndarray

    @property
    def n_ev(self) -> int:
        return len(self.eval_idx)

    @property
    def prior_g(self) -> float:
        return float(self.gains[self.ref_idx].mean())

    @property
    def prior_h(self) -> float:
        return float(self.highs[self.ref_idx].mean())

    @property
    def prior_n(self) -> float:
        return float(self.negs[self.ref_idx].mean())

    @property
    def prior_w(self) -> float:
        return float(self.worths[self.ref_idx].mean())


def _fold_targets(df_all: pd.DataFrame, ref_idx: np.ndarray, eval_idx: np.ndarray) -> _Fold:
    y_all = df_all["Label"].fillna(0).values
    known_mask = np.zeros(len(df_all), dtype=bool)
    known_mask[ref_idx] = True
    return _Fold(
        ref_idx=ref_idx,
        eval_idx=eval_idx,
        ref_df=df_all.loc[ref_idx].reset_index(drop=True),
        ev_df=df_all.loc[eval_idx].reset_index(drop=True),
        known=known_mask.astype(float),
        gains=np.where(known_mask, (y_all - 1.0) / 4.0, 0.0),
        highs=np.where(known_mask, (y_all >= 4).astype(float), 0.0),
        negs=np.where(known_mask, (y_all == 1).astype(float), 0.0),
        worths=np.where(known_mask, (y_all > 1).astype(float), 0.0),
    )


def _smoothed_group(f: _Fold, col: str, m: float) -> np.ndarray:
    """(n_ev, 2): gain và tỷ lệ đáng đọc của nhóm `col` trên hàng tham chiếu, làm trơn về prior với
    khối lượng `m`; nhóm không có hàng tham chiếu nhận prior."""
    prior_g, prior_w = f.prior_g, f.prior_w
    stats_g, stats_w = {}, {}
    for key, grp in f.ref_df.groupby(col):
        cnt = len(grp)
        stats_g[key] = (((grp["Label"].values - 1.0) / 4.0).sum() + m * prior_g) / (cnt + m)
        stats_w[key] = ((grp["Label"].values > 1).sum() + m * prior_w) / (cnt + m)
    return np.column_stack(
        [
            np.array([stats_g.get(k, prior_g) for k in f.ev_df[col]]),
            np.array([stats_w.get(k, prior_w) for k in f.ev_df[col]]),
        ]
    )


def _rule_features(f: _Fold, x_trans: csr_matrix) -> np.ndarray:
    """Trụ cột 1 (4 cột): confidence luật 1-item làm trơn Bayes, lấy TB qua item của bài."""
    prior_g, prior_h, prior_n, prior_w = f.prior_g, f.prior_h, f.prior_n, f.prior_w
    x_tr_ref = x_trans[f.ref_idx]
    item_cnt = np.asarray(x_tr_ref.sum(axis=0)).ravel()
    item_sw = np.asarray(x_tr_ref.T @ f.worths[f.ref_idx]).ravel()
    item_sh = np.asarray(x_tr_ref.T @ f.highs[f.ref_idx]).ravel()
    item_sn = np.asarray(x_tr_ref.T @ f.negs[f.ref_idx]).ravel()
    item_sg = np.asarray(x_tr_ref.T @ f.gains[f.ref_idx]).ravel()

    m_rule = 8.0
    valid_mask = (item_cnt >= 6) & (item_cnt <= 0.4 * len(f.ref_idx))
    conf_w = np.where(valid_mask, (item_sw + m_rule * prior_w) / (item_cnt + m_rule), prior_w)
    conf_h = np.where(valid_mask, (item_sh + m_rule * prior_h) / (item_cnt + m_rule), prior_h)
    conf_n = np.where(valid_mask, (item_sn + m_rule * prior_n) / (item_cnt + m_rule), prior_n)
    mean_g_r = np.where(valid_mask, (item_sg + m_rule * prior_g) / (item_cnt + m_rule), prior_g)

    score_pos = np.maximum(0.0, conf_w - prior_w) * valid_mask
    score_high = np.maximum(0.0, conf_h - prior_h) * valid_mask
    score_neg = np.maximum(0.0, conf_n - prior_n) * valid_mask

    x_tr_ev = x_trans[f.eval_idx]
    row_cnt = np.maximum(1.0, np.asarray(x_tr_ev.sum(axis=1)).ravel())
    return np.column_stack(
        [
            np.asarray(x_tr_ev @ score).ravel() / row_cnt
            for score in (score_pos, score_high, score_neg, mean_g_r)
        ]
    )


def _cluster_features(f: _Fold) -> np.ndarray:
    """Trụ cột 2 (6 cột): mã hoá cụm KMeans(12), KMeans(25), Agglomerative(15) làm trơn về prior."""
    cols = [
        _smoothed_group(f, col, 5.0) for col in ("cluster_km12", "cluster_km25", "cluster_agg15")
    ]
    return np.hstack(cols)


def _knn_label_features(y_ref: np.ndarray, s_ev_ref: np.ndarray) -> np.ndarray:
    """7 cột: cosine TB tới từng lớp nhãn 1–5 (lớp vắng = 0) + gain / worthwhile của top-20 láng giềng."""
    n_ev, n_ref = s_ev_ref.shape
    g_k = (y_ref - 1.0) / 4.0
    w_k = (y_ref > 1).astype(float)
    sim_classes = [
        s_ev_ref[:, y_ref == lbl].mean(axis=1) if np.any(y_ref == lbl) else np.zeros(n_ev)
        for lbl in [1, 2, 3, 4, 5]
    ]
    top_k = min(20, n_ref - 1)
    part_idx = np.argpartition(-s_ev_ref, kth=top_k, axis=1)[:, :top_k]
    top_sims = np.maximum(0.0, s_ev_ref[np.arange(n_ev)[:, None], part_idx])
    sim_sum = top_sims.sum(axis=1) + 1e-6
    return np.column_stack(
        [
            *sim_classes,
            (top_sims * g_k[part_idx]).sum(axis=1) / sim_sum,
            (top_sims * w_k[part_idx]).sum(axis=1) / sim_sum,
        ]
    )


def _author_features(f: _Fold, a_mat: csr_matrix, c_mat: csr_matrix) -> np.ndarray:
    """Đồng tác giả (6 cột): mã hoá tác giả, số bài đã biết, lan truyền 1 bước qua đồng tác giả."""
    prior_g, prior_w = f.prior_g, f.prior_w
    auth_cnt = np.asarray(a_mat.T @ f.known).ravel()
    auth_sg = np.asarray(a_mat.T @ f.gains).ravel()
    auth_sw = np.asarray(a_mat.T @ f.worths).ravel()

    a_ev = a_mat[f.eval_idx]
    n_auth_ev = np.asarray(a_ev.sum(axis=1)).ravel()
    has_auth = n_auth_ev > 0
    p_sum_cnt = np.asarray(a_ev @ auth_cnt).ravel()
    p_sum_sg = np.asarray(a_ev @ auth_sg).ravel()
    p_sum_sw = np.asarray(a_ev @ auth_sw).ravel()

    prior_mass = 2.0 * np.maximum(1.0, n_auth_ev)
    mean_g = np.where(
        has_auth, (p_sum_sg + prior_mass * prior_g) / (p_sum_cnt + prior_mass), prior_g
    )
    mean_w = np.where(
        has_auth, (p_sum_sw + prior_mass * prior_w) / (p_sum_cnt + prior_mass), prior_w
    )

    a_smooth_g = (auth_sg + 2.0 * prior_g) / (auth_cnt + 2.0)
    a_smooth_w = (auth_sw + 2.0 * prior_w) / (auth_cnt + 2.0)
    co_deg = np.asarray(c_mat.sum(axis=1)).ravel()
    co_g = np.where(co_deg > 0, (c_mat @ a_smooth_g) / np.maximum(1.0, co_deg), prior_g)
    co_w = np.where(co_deg > 0, (c_mat @ a_smooth_w) / np.maximum(1.0, co_deg), prior_w)
    p_co_g = np.where(has_auth, (a_ev @ co_g) / np.maximum(1.0, n_auth_ev), prior_g)
    p_co_w = np.where(has_auth, (a_ev @ co_w) / np.maximum(1.0, n_auth_ev), prior_w)
    return np.column_stack([mean_g, mean_w, np.log1p(p_sum_cnt), p_co_g, p_co_w, n_auth_ev])


def _venue_session_features(f: _Fold) -> np.ndarray:
    """Venue, venue-năm, tập DOI và làm trơn kernel theo id trong phiên (10 cột)."""
    prior_g, prior_w, ref_df, ev_df, n_ev = f.prior_g, f.prior_w, f.ref_df, f.ev_df, f.n_ev
    venue_g, venue_w = {}, {}
    for v, grp in ref_df.groupby("venue"):
        venue_g[v] = (grp["Label"].mean() - 1.0) / 4.0
        venue_w[v] = (grp["Label"] > 1).mean()
    f_vg = np.array([venue_g.get(v, prior_g) for v in ev_df["venue"]])
    f_vw = np.array([venue_w.get(v, prior_w) for v in ev_df["venue"]])

    # cột: venue-năm g/w, kernel id h=2.5 g/w, kernel id h=8 g/w
    sess = np.zeros((n_ev, 6))
    for (v, y), grp_ev in ev_df.groupby(["venue", "year"]):
        local_pos = grp_ev.index.values
        vg, vw = venue_g.get(v, prior_g), venue_w.get(v, prior_w)
        grp_ref = ref_df[(ref_df["venue"] == v) & (ref_df["year"] == y)]
        sess[local_pos] = _session_smoothing(grp_ev["id"].values, grp_ref, vg, vw)

    vol_map_g, vol_map_w = {}, {}
    for (v, vol), grp_ref in ref_df.groupby(["venue", "doi_vol"]):
        vg, vw = venue_g.get(v, prior_g), venue_w.get(v, prior_w)
        cnt = len(grp_ref)
        vol_map_g[(v, vol)] = (((grp_ref["Label"].values - 1.0) / 4.0).sum() + 5.0 * vg) / (
            cnt + 5.0
        )
        vol_map_w[(v, vol)] = ((grp_ref["Label"].values > 1).sum() + 5.0 * vw) / (cnt + 5.0)
    ev_vols = list(zip(ev_df["venue"], ev_df["doi_vol"], strict=True))
    vol_g = np.array([vol_map_g.get((v, vol), venue_g.get(v, prior_g)) for v, vol in ev_vols])
    vol_w = np.array([vol_map_w.get((v, vol), venue_w.get(v, prior_w)) for v, vol in ev_vols])
    return np.column_stack([f_vg, f_vw, sess[:, 0], sess[:, 1], vol_g, vol_w, sess[:, 2:]])


def _session_smoothing(
    ev_ids: np.ndarray, grp_ref: pd.DataFrame, vg: float, vw: float
) -> np.ndarray:
    """(n, 6) cho các bài cùng venue-năm: venue-năm làm trơn về venue, rồi kernel theo khoảng cách id
    (h = 2.5 và 8) làm trơn về venue-năm. Không có bài tham chiếu → giá trị của venue."""
    cnt = len(grp_ref)
    if cnt == 0:
        return np.array([vg, vw, vg, vw, vg, vw])
    k_ids = grp_ref["id"].values
    k_g = (grp_ref["Label"].values - 1.0) / 4.0
    k_w = (grp_ref["Label"].values > 1).astype(float)
    vy_g = (k_g.sum() + 5.0 * vg) / (cnt + 5.0)
    vy_w = (k_w.sum() + 5.0 * vw) / (cnt + 5.0)
    diff_mat = np.abs(ev_ids[:, None] - k_ids[None, :]).astype(float)
    wt2, wt8 = np.exp(-diff_mat / 2.5), np.exp(-diff_mat / 8.0)
    return np.column_stack(
        [
            np.full(len(ev_ids), vy_g),
            np.full(len(ev_ids), vy_w),
            (wt2 @ k_g + 1.0 * vy_g) / (wt2.sum(axis=1) + 1.0),
            (wt2 @ k_w + 1.0 * vy_w) / (wt2.sum(axis=1) + 1.0),
            (wt8 @ k_g + 1.5 * vy_g) / (wt8.sum(axis=1) + 1.5),
            (wt8 @ k_w + 1.5 * vy_w) / (wt8.sum(axis=1) + 1.5),
        ]
    )


def _subvenue_features(f: _Fold) -> np.ndarray:
    """Subvenue (2 cột) làm trơn về prior."""
    return _smoothed_group(f, "subvenue", 4.0)


def _norm_author_features(f: _Fold, a_norm: csr_matrix) -> np.ndarray:
    """Tác giả theo tên chuẩn hoá (2 cột)."""
    prior_g, prior_w = f.prior_g, f.prior_w
    na_cnt = np.asarray(a_norm.T @ f.known).ravel()
    na_sg = np.asarray(a_norm.T @ f.gains).ravel()
    na_sw = np.asarray(a_norm.T @ f.worths).ravel()
    a_ev_n = a_norm[f.eval_idx]
    n_keys_ev = np.asarray(a_ev_n.sum(axis=1)).ravel()
    p_cnt_n = np.asarray(a_ev_n @ na_cnt).ravel()
    pm_n = 2.5 * np.maximum(1.0, n_keys_ev)
    return np.column_stack(
        [
            np.where(
                n_keys_ev > 0,
                (np.asarray(a_ev_n @ na_sg).ravel() + pm_n * prior_g) / (p_cnt_n + pm_n),
                prior_g,
            ),
            np.where(
                n_keys_ev > 0,
                (np.asarray(a_ev_n @ na_sw).ravel() + pm_n * prior_w) / (p_cnt_n + pm_n),
                prior_w,
            ),
        ]
    )


def _chapter_features(f: _Fold) -> np.ndarray:
    """Kernel theo số chương DOI trong cùng tập (2 cột); tập s2/ceur và bài thiếu chương giữ prior."""
    ref_df = f.ref_df
    chap_g, chap_w = np.full(f.n_ev, f.prior_g), np.full(f.n_ev, f.prior_w)
    for (v, vol), grp_ev in f.ev_df.groupby(["venue", "doi_vol"]):
        if vol in ("s2", "ceur"):
            continue
        loc_pos = grp_ev.index.values
        grp_ref = ref_df[
            (ref_df["venue"] == v) & (ref_df["doi_vol"] == vol) & (ref_df["doi_chap"] >= 0)
        ]
        if len(grp_ref) > 0:
            wt_ch = np.exp(
                -np.abs(
                    grp_ev["doi_chap"].values[:, None] - grp_ref["doi_chap"].values[None, :]
                ).astype(float)
                / 3.0
            )
            r_g = (grp_ref["Label"].values - 1.0) / 4.0
            r_w = (grp_ref["Label"].values > 1).astype(float)
            chap_g[loc_pos] = (wt_ch @ r_g + r_g.mean()) / (wt_ch.sum(axis=1) + 1.0)
            chap_w[loc_pos] = (wt_ch @ r_w + r_w.mean()) / (wt_ch.sum(axis=1) + 1.0)
    return np.column_stack([chap_g, chap_w])


def compute_cross_features(
    df_all: pd.DataFrame, ref_idx: np.ndarray, eval_idx: np.ndarray, mats: CrossMatrices
) -> tuple[np.ndarray, list[str]]:
    """39 đặc trưng phụ thuộc nhãn cho `eval_idx`, chỉ dùng nhãn của `ref_idx` (rời nhau):

    - Trụ cột 1 (4): luật kết hợp 1-item làm trơn Bayes
    - Trụ cột 2 (6): mã hoá cụm KMeans(12), KMeans(25), Agglomerative(15)
    - Văn bản (7): cosine TF-IDF tới tâm từng lớp + top-20 k-NN
    - Đồng tác giả (6): mã hoá tác giả + lan truyền 1 bước
    - Venue và phiên (10): venue, venue-năm, tập DOI, kernel theo id
    - Subvenue, tác giả chuẩn hoá, chương DOI (6)
    """
    f = _fold_targets(df_all, ref_idx, eval_idx)
    feats = np.hstack(
        [
            _rule_features(f, mats.x_trans),
            _cluster_features(f),
            _knn_label_features(f.ref_df["Label"].values, mats.s_text[np.ix_(eval_idx, ref_idx)]),
            _author_features(f, mats.a_mat, mats.c_mat),
            _venue_session_features(f),
            _subvenue_features(f),
            _norm_author_features(f, mats.a_norm),
            _chapter_features(f),
        ]
    )
    return feats, list(CROSS_FEATURE_NAMES)


def compute_emb_knn_features(
    full: pd.DataFrame, ref_idx: np.ndarray, eval_idx: np.ndarray, s_emb: np.ndarray
) -> np.ndarray:
    """7 đặc trưng k-NN trên cosine embedding cho `eval_idx`, chỉ dùng nhãn của `ref_idx`."""
    return _knn_label_features(full.loc[ref_idx, "Label"].values, s_emb[np.ix_(eval_idx, ref_idx)])
