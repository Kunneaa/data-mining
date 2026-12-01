"""Đặc trưng phụ thuộc nhãn tính theo fold: không được nhìn nhãn của chính dòng cần đánh giá."""

import numpy as np

from paper_priority.modules.featurize import (
    CROSS_FEATURE_NAMES,
    CrossMatrices,
    compute_cross_features,
    compute_emb_knn_features,
)


def _split(full):
    train = np.where(full["is_test"] == 0)[0]
    return train[:60], train[60:]


def _flipped(full, rows):
    out = full.copy()
    out.loc[rows, "Label"] = 6.0 - out.loc[rows, "Label"]
    return out


def test_cross_features_shape_and_no_label_leakage(toy) -> None:
    full, reps = toy
    ref, ev = _split(full)
    mats = CrossMatrices.from_reps(reps)
    feats, names = compute_cross_features(full, ref, ev, mats)
    assert feats.shape == (len(ev), 39)
    assert names == list(CROSS_FEATURE_NAMES) and len(set(names)) == 39
    assert np.isfinite(feats).all()
    same, _ = compute_cross_features(_flipped(full, ev), ref, ev, mats)
    np.testing.assert_array_equal(feats, same)  # nhãn của dòng eval không ảnh hưởng
    moved, _ = compute_cross_features(_flipped(full, ref), ref, ev, mats)
    assert not np.allclose(feats, moved)  # nhãn của dòng tham chiếu thì có


def test_embedding_knn_features_shape_and_no_label_leakage(toy) -> None:
    full, reps = toy
    ref, ev = _split(full)
    s_emb = reps["S_text"]
    feats = compute_emb_knn_features(full, ref, ev, s_emb)
    assert feats.shape == (len(ev), 7)
    assert np.isfinite(feats).all()
    np.testing.assert_array_equal(
        feats, compute_emb_knn_features(_flipped(full, ev), ref, ev, s_emb)
    )
    assert not np.allclose(feats, compute_emb_knn_features(_flipped(full, ref), ref, ev, s_emb))
