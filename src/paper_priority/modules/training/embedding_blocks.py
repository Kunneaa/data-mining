"""Khối đặc trưng cho một embedding bổ sung: Level-1 (LR thứ bậc + Ridge) + k-NN cosine theo fold.

Embedding được trừ vector trung bình (toàn bộ train + test, không nhãn) rồi chuẩn hoá L2: encoder lớn
rất dị hướng (cos trung bình ~0.8) nên không trừ thì LR/k-NN kém hẳn (REPORT §5.2).
"""

import numpy as np
import pandas as pd

from paper_priority.modules.featurize import compute_emb_knn_features
from paper_priority.modules.modeling import Level1Params

from .level1_cv import RepeatSplit, combine_ordinal, level1_oof

BLOCK_DIM = 13  # ord(4) + comb_g + comb_w + k-NN(7)
C_ORD, ALPHA_G, ALPHA_W = 1.0, 12.0, 15.0


def embedding_block_features(
    full: pd.DataFrame, x_emb: np.ndarray, split: RepeatSplit, *, seed: int, tune: bool = False
) -> np.ndarray:
    """(n_rows, 13) cho một lần lặp CV: OOF ở hàng train; hàng test = 0.5 TB fold + 0.5 fit toàn train
    (Level-1, như khối embedding gốc), k-NN của test tham chiếu toàn bộ train. `tune`: chọn (C, alpha)
    trong hàng tham chiếu của từng fold (`Level1Params.tune`)."""
    x_c = x_emb - x_emb.mean(axis=0, keepdims=True)
    x_c /= np.maximum(1e-9, np.linalg.norm(x_c, axis=1, keepdims=True))
    s_emb = x_c @ x_c.T
    ords, gains, worths = level1_oof(
        full, x_c, split, Level1Params(C_ORD, ALPHA_G, ALPHA_W, seed, tune=tune)
    )
    knn = np.zeros((len(full), 7))
    for ref, ev in split.fold_rows():
        knn[ev] = compute_emb_knn_features(full, ref, ev, s_emb)
    knn[split.test] = compute_emb_knn_features(full, split.train, split.test, s_emb)
    return np.column_stack([ords, *combine_ordinal(ords, gains, worths), knn])
