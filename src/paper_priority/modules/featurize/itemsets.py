"""Pillar 1 (itemset): Apriori tới 3 item trên ma trận giao dịch và bảng đếm itemset theo lớp nhãn.

Giao dịch = n-gram tiêu đề + venue + tiền tố DOI (`build_unsupervised_representations`, khoá `X_trans`).
Có tên item thì hai n-gram chung từ (vd "set" và "answer set") không cùng nằm trong một itemset:
chúng cùng xuất hiện vì cách tách n-gram chứ không phải vì dữ liệu.
Bảng này chỉ để mô tả (REPORT §4.1, `scripts/build_dm_tables.py`); pipeline dự đoán không dùng.
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

MAX_ITEMSET_SIZE = 3
MAX_SUPPORT = 0.5  # item có mặt ở hơn nửa số giao dịch không phân biệt được lớp
NON_TEXT_PREFIXES = ("venue_", "doi_")  # item venue/DOI của X_trans, không tách thành từ


def _shares_token(names: list[str]) -> np.ndarray:
    """(m, m) True khi hai item tiêu đề có chung ít nhất một từ."""
    tokens = [set() if n.startswith(NON_TEXT_PREFIXES) else set(n.split()) for n in names]
    return np.array([[bool(a & b) for b in tokens] for a in tokens], dtype=bool).reshape(
        len(names), len(names)
    )


def mine_frequent_itemsets(
    x_bin: csr_matrix,
    min_count: int,
    max_size: int = MAX_ITEMSET_SIZE,
    item_names: list[str] | None = None,
) -> list[tuple[tuple[int, ...], int]]:
    """Apriori đếm theo cột: mọi itemset 1..max_size có ở >= min_count giao dịch (item > 50% bị bỏ).

    `item_names` (tên cột của x_bin) bật ràng buộc n-gram rời nhau về từ; ràng buộc đóng với tập con
    nên vẫn tỉa theo nguyên lý Apriori.
    """
    n_rows = x_bin.shape[0]
    counts = np.asarray(x_bin.sum(axis=0)).ravel()
    items = np.nonzero((counts >= min_count) & (counts <= MAX_SUPPORT * n_rows))[0]
    found = [((int(i),), int(counts[i])) for i in items]
    if max_size < 2 or len(items) < 2:
        return found
    dense = x_bin[:, items].toarray().astype(np.int32)
    co = dense.T @ dense
    frequent = np.triu(co >= min_count, k=1)
    if item_names is not None:
        frequent &= ~_shares_token([item_names[i] for i in items])
    pairs = list(zip(*np.nonzero(frequent), strict=True))
    found += [((int(items[a]), int(items[b])), int(co[a, b])) for a, b in pairs]
    if max_size >= 3:
        found += _frequent_triples(dense, items, frequent | frequent.T, pairs, min_count)
    return found


def _frequent_triples(
    dense: np.ndarray,
    items: np.ndarray,
    frequent: np.ndarray,
    pairs: list[tuple[int, int]],
    min_count: int,
) -> list[tuple[tuple[int, ...], int]]:
    """Ứng viên (a, b, c) chỉ khi cả ba cặp con đều phổ biến (nguyên lý Apriori), rồi đếm thật."""
    out = []
    for a, b in pairs:
        cand = np.nonzero(frequent[a, b + 1 :] & frequent[b, b + 1 :])[0] + b + 1
        if cand.size == 0:
            continue
        counts = (dense[:, a] * dense[:, b]) @ dense[:, cand]
        out += [
            ((int(items[a]), int(items[b]), int(items[c])), int(k))
            for c, k in zip(cand, counts, strict=True)
            if k >= min_count
        ]
    return out


def itemset_rule_table(
    x_bin: csr_matrix, labels: np.ndarray, min_count: int, item_names: list[str] | None = None
) -> pd.DataFrame:
    """Mỗi itemset phổ biến trên các dòng có nhãn: số item, số dòng khớp và số dòng khớp của từng lớp
    (worth: y > 1, high: y >= 4, neg: y = 1) — đầu vào của `reporting.export_itemset_rules`."""
    targets = {"worth": labels > 1, "high": labels >= 4, "neg": labels == 1}
    dense = x_bin.toarray().astype(bool)
    rows = []
    for items, count in mine_frequent_itemsets(x_bin, min_count, item_names=item_names):
        hit = dense[:, list(items)].all(axis=1)
        row: dict[str, object] = {"items": items, "size": len(items), "count": count}
        for name, target in targets.items():
            row[f"hits_{name}"] = int(target[hit].sum())
        rows.append(row)
    return pd.DataFrame(rows)
