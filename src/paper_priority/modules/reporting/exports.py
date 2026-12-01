"""Xuất bảng luật kết hợp và hồ sơ cụm cho báo cáo."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

ITEMSET_MIN_IMPROVEMENT = 0.05  # luật nhiều item phải hơn mọi tập con ít nhất 5 điểm confidence
_RULE_CLASSES = (("worth", "worthwhile"), ("high", "high_4_5"), ("neg", "do_not_read"))
_RULE_GROUPS = (
    ("high", "high_4_5", "top_high_priority_4_5"),
    ("worth", "worthwhile", "top_worthwhile_2_5"),
    ("neg", "do_not_read", "top_do_not_read_1"),
)
_TOP_RULE_COUNTS = (
    40,
    30,
    40,
)  # association_rules.csv: số luật giữ của từng nhóm trong _RULE_GROUPS


def export_top_association_rules(
    full: pd.DataFrame,
    x_trans: csr_matrix,
    item_names: list[str],
    train_indices: np.ndarray,
    out_path: str,
) -> pd.DataFrame:
    """Mine 1-itemset and 2-itemset association rules and export top positive/negative rules."""
    x_tr = x_trans[train_indices].toarray()
    y_tr = full.loc[train_indices, "Label"].values
    n = len(y_tr)
    y_worth, y_high, y_neg = (
        (y_tr > 1).astype(float),
        (y_tr >= 4).astype(float),
        (y_tr == 1).astype(float),
    )
    p_w, p_h, p_neg = float(y_worth.mean()), float(y_high.mean()), float(y_neg.mean())

    def rule_row(itemset: str, size: int, mask: np.ndarray) -> dict:
        cnt = int(mask.sum())
        cw, ch, cn = (float(y[mask].mean()) for y in (y_worth, y_high, y_neg))
        return {
            "itemset": itemset,
            "size": size,
            "count": cnt,
            "support": round(cnt / n, 4),
            "conf_worthwhile": round(cw, 4),
            "lift_worthwhile": round(cw / p_w, 4),
            "conf_high_4_5": round(ch, 4),
            "lift_high_4_5": round(ch / p_h, 4),
            "conf_do_not_read": round(cn, 4),
            "lift_do_not_read": round(cn / p_neg, 4),
        }

    freq_1 = np.where(x_tr.sum(axis=0) >= 10)[0]
    rules = [rule_row(item_names[j], 1, x_tr[:, j] > 0) for j in freq_1]
    for a_pos, i in enumerate(freq_1):
        col_i = x_tr[:, i] > 0
        for j in freq_1[a_pos + 1 :]:
            mask = col_i & (x_tr[:, j] > 0)
            if mask.sum() >= 10:
                rules.append(rule_row(f"{item_names[i]} & {item_names[j]}", 2, mask))

    rules_df = pd.DataFrame(rules)
    combined = pd.concat(
        [
            rules_df.sort_values([f"lift_{col}", "count"], ascending=[False, False])
            .head(top)
            .assign(rule_group=group)
            for (_, col, group), top in zip(_RULE_GROUPS, _TOP_RULE_COUNTS, strict=True)
        ],
        ignore_index=True,
    )
    combined.to_csv(out_path, index=False)
    return combined


def export_itemset_rules(
    rules: pd.DataFrame,
    item_names: list[str],
    labels: np.ndarray,
    out_path: str,
    top: int = 15,
) -> pd.DataFrame:
    """Top luật 2–3 item có ích theo lift cho y>=4, y>1, y=1 (confidence thô như association_rules).

    `rules` là `itemset_rule_table` trên toàn bộ train (cột items, size, count, hits_<lớp>). Một luật
    được giữ khi confidence vượt mọi tập con thật sự, kể cả tập rỗng (tỷ lệ nền), ít nhất
    ITEMSET_MIN_IMPROVEMENT (minimum improvement, Bayardo et al. 1999): itemset chỉ lặp lại luật
    của một tập con thì không thêm thông tin.
    """
    priors = {
        "worth": np.mean(labels > 1),
        "high": np.mean(labels >= 4),
        "neg": np.mean(labels == 1),
    }
    count = rules["count"].to_numpy()
    table = pd.DataFrame(
        {
            "itemset": [" & ".join(item_names[i] for i in s) for s in rules["items"]],
            "size": rules["size"].to_numpy(),
            "count": count,
            "support": np.round(count / len(labels), 4),
        }
    )
    conf = {cls: rules[f"hits_{cls}"].to_numpy() / count for cls in priors}
    for cls, col in _RULE_CLASSES:
        table[f"conf_{col}"] = conf[cls].round(4)
        table[f"lift_{col}"] = (conf[cls] / priors[cls]).round(4)
    groups = []
    for cls, col, group in _RULE_GROUPS:
        by_items = dict(zip(rules["items"], conf[cls], strict=True))
        best_sub = [
            max([priors[cls]] + [by_items[c] for k in range(1, len(s)) for c in combinations(s, k)])
            for s in rules["items"]
        ]
        improvement = conf[cls] - np.array(best_sub)
        keep = (table["size"] >= 2) & (improvement >= ITEMSET_MIN_IMPROVEMENT)
        groups.append(
            table[keep]
            .assign(improvement=improvement[keep].round(4), rule_group=group)
            .sort_values([f"lift_{col}", "count"], ascending=[False, False])
            .head(top)
        )
    combined = pd.concat(groups, ignore_index=True)
    combined.to_csv(out_path, index=False)
    return combined


def export_cluster_profiles(
    full: pd.DataFrame,
    vec_word: TfidfVectorizer,
    x_word: csr_matrix,
    out_path: str,
    cluster_col: str = "cluster_km12",
) -> pd.DataFrame:
    """Summarize each cluster of `cluster_col` (default: K-Means k=12) with top keywords and label stats."""
    feature_names = np.array(vec_word.get_feature_names_out())
    train_mask = full["is_test"].values == 0
    profiles = []
    for cid in sorted(full[cluster_col].unique()):
        c_mask = full[cluster_col].values == cid
        tr_c_mask = c_mask & train_mask
        mean_tfidf = np.asarray(x_word[c_mask].mean(axis=0)).ravel()
        y_c = full.loc[tr_c_mask, "Label"].values
        profiles.append(
            {
                "cluster_id": int(cid),
                "total_papers": int(c_mask.sum()),
                "train_papers": int(tr_c_mask.sum()),
                "test_papers": int((c_mask & ~train_mask).sum()),
                "mean_label": round(float(np.mean(y_c)), 4),
                "worthwhile_rate": round(float(np.mean(y_c > 1)), 4),
                "high_priority_rate": round(float(np.mean(y_c >= 4)), 4),
                "top_terms": ", ".join(feature_names[np.argsort(-mean_tfidf)[:8]]),
            }
        )
    profiles_df = pd.DataFrame(profiles).sort_values("mean_label", ascending=False)
    profiles_df.to_csv(out_path, index=False)
    return profiles_df
