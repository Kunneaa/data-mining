"""Khối dự đoán của encoder tiêu đề fine-tune trong từng fold (bật bằng PAPER_PRIORITY_FT_BLOCK).

Encoder cần torch nên được fine-tune ngoài pipeline (scripts/build_ft_title_oof.py); pipeline chỉ đọc cache
artifacts/title_ft_<khoá>_s<seed>.npz. Cache giữ fold đã giữ lại từng hàng train: nếu cách chia fold của
cache khác của lần chạy thì một hàng có thể nhận dự đoán của mô hình đã thấy nhãn của nó, nên lệch là lỗi.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .level1_cv import RepeatSplit

FT_BLOCK_DIM = 4  # P(y > 1) .. P(y > 4)


def finetuned_block_features(
    cache_path: Path, full: pd.DataFrame, split: RepeatSplit, rep_idx: int
) -> np.ndarray:
    """(n_rows, 4) của lần lặp `rep_idx`: hàng train là dự đoán của mô hình fine-tune không thấy nhãn của
    nó, hàng test là TB các mô hình fold. Cache thiếu, lệch id hoặc lệch fold → lỗi."""
    if not cache_path.exists():
        raise FileNotFoundError(
            f"{cache_path} not found: build it with scripts/build_ft_title_oof.py for this seed"
        )
    cache = np.load(cache_path)
    if not np.array_equal(cache["ids"], full["id"].to_numpy()):
        raise ValueError(f"{cache_path} was built for other rows (ids differ)")
    fold_of = cache["fold"][rep_idx]
    held_out = [np.all(fold_of[ev] == fi) for fi, (_, ev) in enumerate(split.fold_rows())]
    if not all(held_out) or np.any(fold_of[split.test] != -1):
        raise ValueError(
            f"{cache_path} was built for other folds (repeat {rep_idx}): using it would leak labels"
        )
    return cache["pred"][rep_idx].astype(np.float64)
