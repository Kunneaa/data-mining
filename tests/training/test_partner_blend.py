"""Trộn với Package V2: công thức trộn hạng, tầng trộn chỉ học trên fold khác, và từ chối cache sai hàng."""

from dataclasses import fields, replace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from paper_priority.modules.datasets import TARGET_MIN_ID
from paper_priority.modules.training import partner_blend
from paper_priority.modules.training.partner_stack import (
    N_FOLDS,
    PartnerPreds,
    partner_priorities,
    select_expected_best,
    stack_predictions,
)

N_TRAIN, N_TEST, N_MODELS, N_EARLY = 200, 40, 3, 20


def _toy_preds() -> tuple[PartnerPreds, np.ndarray]:
    """Dự đoán có tín hiệu của ba mô hình; 20 bài train đầu nằm ngoài pool id >= 713."""
    rng = np.random.default_rng(0)
    label = rng.integers(1, 6, size=N_TRAIN).astype(float)
    signal = np.concatenate([(label - 3.0) / 1.5, rng.normal(size=N_TEST)])

    def preds(bias: float) -> np.ndarray:
        noise = rng.normal(scale=0.8, size=(N_TRAIN + N_TEST, N_MODELS))
        return expit(signal[:, None] + noise + bias)

    g, u = preds(-0.3), preds(0.6)
    ids = np.arange(TARGET_MIN_ID - N_EARLY, TARGET_MIN_ID - N_EARLY + N_TRAIN + N_TEST)
    is_proc = np.zeros(N_TRAIN + N_TEST, dtype=np.int8)
    is_proc[[N_EARLY + 5, N_TRAIN + 3]] = 1
    preds_all = PartnerPreds(
        train_ids=ids[:N_TRAIN],
        test_ids=ids[N_TRAIN:],
        fold=np.arange(N_TRAIN) % N_FOLDS,
        train_is_proc=is_proc[:N_TRAIN],
        test_is_proc=is_proc[N_TRAIN:],
        oof_g=g[:N_TRAIN],
        oof_u=u[:N_TRAIN],
        test_g=g[N_TRAIN:],
        test_u=u[N_TRAIN:],
    )
    return preds_all, label


def _save(preds: PartnerPreds, path) -> None:
    np.savez(path, **{f.name: getattr(preds, f.name) for f in fields(preds)})


def test_rank_blend_averages_ranks_and_keep_counts() -> None:
    ours = np.array([9.0, 5.0, 2.0, 0.0, 0.0, 0.0])
    partner = np.array([7.0, 8.0, 0.0, 3.0, 1.0, 0.0])
    out = partner_blend.rank_blend(ours, partner)
    # tổng hạng: 6+5, 5+6, 4+1.5, 2+4, 2+3, 2+1.5; giữ round((3 + 4) / 2) = 4 bài (làm tròn về số
    # chẵn), hai bài đầu hoà nên xếp theo `ours`, bài 4 (tổng 6) đứng trên bài 3 (tổng 5.5)
    assert out.tolist() == [10.0, 7.0, 1.0, 4.0, 0.0, 0.0]


def test_rank_blend_keeps_nothing_when_both_lists_exclude_everything() -> None:
    assert partner_blend.rank_blend(np.zeros(4), np.zeros(4)).tolist() == [0.0] * 4


def test_selection_prefers_the_papers_with_high_predictions() -> None:
    g = np.array([0.9, 0.8, 0.7, 0.02, 0.01])
    u = np.array([0.95, 0.9, 0.9, 0.03, 0.02])
    assert select_expected_best(g, u).tolist() == [True, True, True, False, False]


def test_selection_handles_a_batch_without_any_expected_gain() -> None:
    assert not select_expected_best(np.zeros(5), np.zeros(5)).any()


def test_partner_priorities_cover_the_pool_and_drop_proceedings() -> None:
    preds, label = _toy_preds()
    oof, test = partner_priorities(preds, label)
    assert oof.shape == (N_TRAIN,) and test.shape == (N_TEST,)
    assert (oof[:N_EARLY] == 0).all()  # ngoài pool
    assert oof[N_EARLY + 5] == 0 and test[3] == 0  # tập kỷ yếu
    pool = slice(N_EARLY, None)
    assert 0 < (oof[pool] > 0).sum() < N_TRAIN - N_EARLY
    assert label[pool][oof[pool] > 0].mean() > label[pool][oof[pool] == 0].mean()


# Tám bài đầu của pool và của test: số do main() gốc (teammate-package 6994e36, src/ensemble_v2.py) tính
# trên chính `_toy_preds`, lấy ứng viên global_simplex (rank_g) và clean_blend (gain, worth).
REFERENCE = {
    "oof": {
        "rank_g": [0.23425, 0.6743, 0.62591, 0.19616, 0.3884, 0.79225, 0.31851, 0.28229],
        "gain": [0.24578, 0.81366, 0.76666, 0.20432, 0.45633, 0.86364, 0.3683, 0.30321],
        "worth": [0.66637, 0.98592, 0.97588, 0.12795, 0.30536, 0.99848, 0.5479, 0.48641],
    },
    "test": {
        "rank_g": [0.06221, 0.17526, 0.42002, 0.5852, 0.55371, 0.3311, 0.76528, 0.25424],
        "gain": [0.11667, 0.18797, 0.51056, 0.72862, 0.69201, 0.3747, 0.86668, 0.26902],
        "worth": [0.18056, 0.80135, 0.9245, 0.99291, 0.9365, 0.27139, 0.97595, 0.37281],
    },
}


def test_stacking_matches_the_original_package_v2_code() -> None:
    oof, test = stack_predictions(*_toy_preds())
    for name in ("rank_g", "gain", "worth"):
        got = getattr(oof, name)[N_EARLY : N_EARLY + 8]
        np.testing.assert_allclose(got, REFERENCE["oof"][name], atol=1e-4)
        np.testing.assert_allclose(getattr(test, name)[:8], REFERENCE["test"][name], atol=1e-4)


def test_stacked_predictions_of_a_fold_ignore_the_labels_of_that_fold() -> None:
    preds, label = _toy_preds()
    held = preds.fold == 0
    changed = np.where(held, 6.0 - label, label)
    before, _ = stack_predictions(preds, label)
    after, _ = stack_predictions(preds, changed)
    for name in ("rank_g", "gain", "worth"):
        np.testing.assert_array_equal(getattr(before, name)[held], getattr(after, name)[held])
        assert not np.array_equal(getattr(before, name)[~held], getattr(after, name)[~held])


def test_blend_replaces_priorities_of_the_submission(tmp_path) -> None:
    preds, label = _toy_preds()
    path = tmp_path / "toy_preds.npz"
    _save(preds, path)
    labels = pd.Series(label, index=preds.train_ids)
    pool_ids = preds.train_ids[N_EARLY:]
    pool_priority = pd.Series(np.where(label[N_EARLY:] > 2, label[N_EARLY:], 0.0), index=pool_ids)
    shuffled = np.random.default_rng(1).permutation(
        preds.test_ids
    )  # thứ tự hàng của Submission.csv
    ours = np.where(np.arange(N_TEST) < 20, 10.0 - np.arange(N_TEST) / 10, 0.0)
    sub = pd.DataFrame({"id": shuffled, "priority": ours})

    out = partner_blend.blend_with_partner(sub, labels, pool_priority, path)

    _, test = partner_priorities(preds, label)
    partner = pd.Series(test, index=preds.test_ids).loc[shuffled].to_numpy()
    assert out["id"].tolist() == shuffled.tolist()
    np.testing.assert_array_equal(out["priority"], partner_blend.rank_blend(ours, partner))


def test_rejects_a_missing_cache_and_a_cache_for_other_rows(tmp_path) -> None:
    preds, label = _toy_preds()
    labels = pd.Series(label, index=preds.train_ids)
    pool = pd.Series(1.0, index=preds.train_ids[N_EARLY:])
    sub = pd.DataFrame({"id": preds.test_ids, "priority": 1.0})
    with pytest.raises(FileNotFoundError, match="build_partner_cache"):
        partner_blend.blend_with_partner(sub, labels, pool, tmp_path / "none.npz")
    path = tmp_path / "toy_preds.npz"
    _save(replace(preds, test_ids=preds.test_ids + 1), path)
    with pytest.raises(ValueError, match="other rows"):
        partner_blend.blend_with_partner(sub, labels, pool, path)
    _save(preds, path)
    with pytest.raises(ValueError, match="other rows"):  # cache thừa một bài so với bài nộp
        partner_blend.blend_with_partner(sub.iloc[1:], labels, pool, path)
    _save(replace(preds, train_ids=np.zeros_like(preds.train_ids)), path)
    with pytest.raises(ValueError, match="other rows"):
        partner_blend.blend_with_partner(sub, labels, pool, path)
