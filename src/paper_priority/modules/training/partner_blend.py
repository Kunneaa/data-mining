"""Trộn hạng 50/50 bài nộp của pipeline với Package V2 (bật bằng PAPER_PRIORITY_PARTNER_BLEND).

Cache artifacts/<khoá>_preds.npz (scripts/build_partner_cache.py) giữ dự đoán của các mô hình thành viên;
tầng trộn của Package V2 chạy lại trong `partner_stack`. Công thức trộn không có tham số nào được dò.
"""

from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

from paper_priority.modules.evaluation import compute_competition_metric, evaluate_private_splits
from paper_priority.shared.logger import get_logger

from .partner_stack import PartnerPreds, partner_priorities

log = get_logger(__name__)


def rank_blend(ours: np.ndarray, partner: np.ndarray) -> np.ndarray:
    """Priority trộn của cùng một lô bài: TB hạng phần trăm của hai danh sách (bài bị loại đồng hạng
    cuối), số bài giữ = TB số bài giữ của hai danh sách, không giữ bài cả hai cùng loại. Điểm
    trộn bằng nhau → theo `ours`; điểm là tổng số thực nên vài cặp hoà về lý thuyết vẫn lệch ở chữ số cuối
    (giữ nguyên vì đây là công thức của file đã nộp). Bài được giữ nhận priority cách đều từ 10 xuống 1."""
    score = (pd.Series(ours).rank(pct=True) + pd.Series(partner).rank(pct=True)).to_numpy() / 2
    n_keep = round((np.sum(ours > 0) + np.sum(partner > 0)) / 2)
    order = np.lexsort((-ours, -score))
    kept = order[(ours[order] > 0) | (partner[order] > 0)][:n_keep]
    out = np.zeros(len(ours))
    out[kept] = np.round(np.linspace(10.0, 1.0, len(kept)), 6)
    return out


def load_partner_preds(path: Path) -> PartnerPreds:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: build it with scripts/build_partner_cache.py")
    cache = np.load(path)
    return PartnerPreds(**{f.name: cache[f.name] for f in fields(PartnerPreds)})


def _require_same_rows(cache_ids: np.ndarray, ids: np.ndarray) -> None:
    """Cache phải có đúng tập bài này: thừa bài cũng đổi tập được chọn vì điểm kỳ vọng tính trên cả lô."""
    if not np.array_equal(np.sort(cache_ids), np.sort(ids)):
        raise ValueError("partner cache was built for other rows (ids differ)")


def _aligned(values: np.ndarray, ids: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """`values` (theo `ids`) xếp lại theo `wanted`."""
    return pd.Series(values, index=ids).loc[wanted].to_numpy()


def blend_with_partner(
    sub_out: pd.DataFrame, labels: pd.Series, pool_priority: pd.Series, path: Path
) -> pd.DataFrame:
    """Bài nộp sau khi trộn; log điểm OOF của hai thành phần và bản trộn trên pool.

    `labels`: nhãn train theo id; `pool_priority`: priority OOF của pipeline trên pool id >= 713 theo id.
    """
    preds = load_partner_preds(path)
    _require_same_rows(preds.train_ids, labels.index.to_numpy())
    _require_same_rows(preds.test_ids, sub_out["id"].to_numpy())
    label = _aligned(labels.to_numpy(dtype=float), labels.index.to_numpy(), preds.train_ids)
    oof, test = partner_priorities(preds, label)

    pool_ids = pool_priority.index.to_numpy()
    y, ours = labels.loc[pool_ids].to_numpy(dtype=float), pool_priority.to_numpy(dtype=float)
    theirs = _aligned(oof, preds.train_ids, pool_ids)
    for name, prio in (
        ("pipeline", ours),
        ("partner", theirs),
        ("blend", rank_blend(ours, theirs)),
    ):
        score, q, r = compute_competition_metric(y, prio, pool_ids)
        sim, std, _, _ = evaluate_private_splits(y, prio, pool_ids)
        log.info(
            f"Partner blend OOF [{name}]: {score:.4f} (Q={q:.4f}, R={r:.4f}) | 298 sim {sim:.4f} ± {std:.4f}"
        )
    partner = _aligned(test, preds.test_ids, sub_out["id"].to_numpy())
    return sub_out.assign(priority=rank_blend(sub_out["priority"].to_numpy(), partner))
