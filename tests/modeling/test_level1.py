"""Khối Level-1: LogisticRegression thứ bậc P(y>k) + Ridge gain/worthwhile."""

import numpy as np

from paper_priority.modules.modeling import Level1Params, fit_predict_level1_block
from paper_priority.modules.modeling.level1 import TUNE_ALPHA_GRID, TUNE_C_GRID

P = Level1Params(1.0, 1.0, 1.0, 42)
P_BIN = Level1Params(1.0, 1.0, 1.0, 42, fit_ordinal=False)


def _separable():
    rng = np.random.default_rng(0)
    y = np.repeat([1.0, 2.0, 3.0, 4.0, 5.0], 12)
    x = np.column_stack([y + rng.normal(0, 0.3, len(y)), rng.normal(size=len(y))])
    return x, y, np.arange(0, 60, 2), np.arange(1, 60, 2)


def test_ordinal_block_shapes_probabilities_and_ordering() -> None:
    x, y, ref, ev = _separable()
    ords, gains, worths = fit_predict_level1_block(x, ref, [ev, ref], y[ref], np.ones(len(ref)), P)
    assert [o.shape for o in ords] == [(30, 4), (30, 4)]
    assert all(((o >= 0) & (o <= 1)).all() for o in ords)
    assert [g.shape for g in gains] == [(30,), (30,)]
    assert [w.shape for w in worths] == [(30,), (30,)]
    y_ev = y[ev]
    for k in range(4):  # P(y > k+1) cao hơn ở bài nhãn 5 so với bài nhãn 1
        assert ords[0][y_ev == 5, k].mean() > ords[0][y_ev == 1, k].mean()
    assert gains[0][y_ev == 5].mean() > gains[0][y_ev == 1].mean()


def test_binary_mode_fills_only_first_column() -> None:
    x, y, ref, ev = _separable()
    ords, _, _ = fit_predict_level1_block(x, ref, [ev], y[ref], np.ones(len(ref)), P_BIN)
    assert not ords[0][:, 1:].any()
    assert ((ords[0][:, 0] > 0) & (ords[0][:, 0] < 1)).all()


def test_sample_weights_change_the_fit() -> None:
    x, y, ref, ev = _separable()
    sw = np.where(y[ref] >= 4, 5.0, 1.0)
    _, g_flat, _ = fit_predict_level1_block(x, ref, [ev], y[ref], np.ones(len(ref)), P)
    _, g_weighted, _ = fit_predict_level1_block(x, ref, [ev], y[ref], sw, P)
    assert not np.allclose(g_flat[0], g_weighted[0])


def test_tuned_block_picks_from_the_grid_and_keeps_shapes() -> None:
    x, y, ref, ev = _separable()
    tuned = Level1Params(1.0, 1.0, 1.0, 42, tune=True)
    ords, gains, worths = fit_predict_level1_block(x, ref, [ev], y[ref], np.ones(len(ref)), tuned)
    assert ords[0].shape == (30, 4) and gains[0].shape == worths[0].shape == (30,)
    clf, reg = tuned.classifier(), tuned.regressor(1.0)
    clf.fit(x[ref], (y[ref] > 2).astype(int))
    reg.fit(x[ref], (y[ref] - 1) / 4)
    assert float(np.atleast_1d(clf.C_)[0]) in TUNE_C_GRID
    assert reg.alpha_ in TUNE_ALPHA_GRID
