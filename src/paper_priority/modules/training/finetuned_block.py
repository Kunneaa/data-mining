"""Khối dự đoán của encoder tiêu đề fine-tune trong từng fold (bật bằng PAPER_PRIORITY_FT_BLOCK).

Encoder cần torch nên được fine-tune ngoài pipeline (scripts/build_ft_title_oof.py); pipeline chỉ đọc cache
artifacts/title_ft_<khoá>_s<seed>.npz. Cache giữ fold đã giữ lại từng hàng train: nếu cách chia fold của
cache khác của lần chạy thì một hàng có thể nhận dự đoán của mô hình đã thấy nhãn của nó, nên lệch là lỗi.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .level1_cv import RepeatSplit

FT_BLOCK_DIM = 4  # P(y > 1) .. P(y > 4)
SCIENCE_ENCODERS = ("specter2_ft", "scibert_ft")
AVG5S_ENCODERS = ("bge_small_ft", "bge_base_ft", "deberta_v3_base_ft", *SCIENCE_ENCODERS)


def finetuned_block_features(
    cache_path: Path,
    full: pd.DataFrame,
    split: RepeatSplit,
    rep_idx: int,
    *,
    require_target: bool = False,
) -> np.ndarray:
    """(n_rows, 4) của lần lặp `rep_idx`: hàng train là dự đoán của mô hình fine-tune không thấy nhãn của
    nó, hàng test là TB các mô hình fold. Cache thiếu, lệch id hoặc lệch fold → lỗi."""
    if not cache_path.exists():
        raise FileNotFoundError(
            f"{cache_path} not found: build it with scripts/build_ft_title_oof.py for this seed"
        )
    with np.load(cache_path) as cache:
        if not np.array_equal(cache["ids"], full["id"].to_numpy()):
            raise ValueError(f"{cache_path} was built for other rows (ids differ)")
        if require_target and "train_target_sha256" not in cache:
            raise ValueError(f"{cache_path} has no training target fingerprint")
        if "train_target_sha256" in cache:
            targets = full.loc[split.train, ["id", "Label"]].to_numpy(dtype="<i8")
            if hashlib.sha256(targets.tobytes()).hexdigest() != cache["train_target_sha256"].item():
                raise ValueError(f"{cache_path} was built for different training targets")
        fold_of = cache["fold"][rep_idx]
        pred = cache["pred"][rep_idx].astype(np.float64)
    if pred.shape != (len(full), FT_BLOCK_DIM) or not np.all((pred >= 0) & (pred <= 1)):
        raise ValueError(f"{cache_path} contains invalid ordinal probabilities")
    held_out = [np.all(fold_of[ev] == fi) for fi, (_, ev) in enumerate(split.fold_rows())]
    if not all(held_out) or np.any(fold_of[split.test] != -1):
        raise ValueError(
            f"{cache_path} was built for other folds (repeat {rep_idx}): using it would leak labels"
        )
    return pred


def avg5s_features(
    directory: Path, seed: int, full: pd.DataFrame, split: RepeatSplit, rep_idx: int
) -> tuple[np.ndarray, np.ndarray]:
    """AVG5S cho stacking và trung bình bốn xác suất của hai encoder khoa học cho bước chọn bài."""
    members = {
        key: finetuned_block_features(
            directory / f"title_ft_{key}_s{seed}.npz",
            full,
            split,
            rep_idx,
            require_target=key in SCIENCE_ENCODERS,
        )
        for key in AVG5S_ENCODERS
    }
    # Khi nộp, cache trung bình được lưu ở float32 rồi đọc lại ở float64.
    avg = np.mean(list(members.values()), axis=0).astype(np.float32).astype(np.float64)
    science = np.mean([members[k] for k in SCIENCE_ENCODERS], axis=0)
    return avg, science
