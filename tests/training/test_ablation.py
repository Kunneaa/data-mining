"""Ablation bỏ từng nhóm đặc trưng ở Level-2 (PAPER_PRIORITY_ANALYSIS)."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from paper_priority.modules.featurize import CROSS_FEATURE_NAMES
from paper_priority.modules.training import (
    BLOCK_DIM,
    FT_BLOCK_DIM,
    AblationSetup,
    RepeatMeta,
    ablation,
    feature_groups,
    run_group_ablation,
)


def test_feature_groups_cover_every_meta_column_exactly_once() -> None:
    groups = feature_groups(["e5_large_t"])
    n_cols = 14 + len(CROSS_FEATURE_NAMES) + 7 + BLOCK_DIM + 8
    cols = np.sort(np.concatenate(list(groups.values())))
    np.testing.assert_array_equal(cols, np.arange(n_cols))
    assert list(groups) == [
        "tfidf", "embeddings", "joint", "rules", "clusters", "authors", "venue_session",
        "extra:e5_large_t", "static",
    ]  # fmt: skip
    assert groups["static"].tolist() == list(range(n_cols - 8, n_cols))  # metadata tĩnh ở cuối


def test_finetuned_block_sits_between_the_extra_blocks_and_static() -> None:
    groups = feature_groups(["e5_large_t"], ["bge_small_ft"])
    start = 14 + len(CROSS_FEATURE_NAMES) + 7 + BLOCK_DIM
    assert groups["extra:bge_small_ft"].tolist() == list(range(start, start + FT_BLOCK_DIM))
    assert groups["static"].tolist() == list(range(start + FT_BLOCK_DIM, start + FT_BLOCK_DIM + 8))
    cols = np.sort(np.concatenate(list(groups.values())))
    np.testing.assert_array_equal(cols, np.arange(start + FT_BLOCK_DIM + 8))


def test_cross_features_fall_in_the_group_named_by_their_prefix() -> None:
    groups = feature_groups([])
    named = {
        g: [CROSS_FEATURE_NAMES[c - 14] for c in cols if 14 <= c < 53] for g, cols in groups.items()
    }
    assert named["rules"] == [n for n in CROSS_FEATURE_NAMES if n.startswith("rule_")]
    assert {"coauth_gain", "num_authors", "norm_auth_worth"} <= set(named["authors"])
    assert {"venue_gain", "id_knn_g8", "subvenue_worth", "doi_chap_knn_gain"} <= set(
        named["venue_session"]
    )
    assert {"sim_lbl1", "knn_text_worth"} <= set(named["tfidf"])
    assert groups["embeddings"].tolist() == [
        *range(6, 12),
        *range(53, 60),
    ]  # Level-1 + k-NN embedding


def test_dropping_the_informative_group_lowers_auc_and_dropping_noise_does_not() -> None:
    rng = np.random.default_rng(0)
    n = 240
    latent = rng.normal(size=n)
    label = np.clip(np.round(3 + 1.2 * latent + rng.normal(0, 0.6, n)), 1, 5)
    full = pd.DataFrame({"id": np.arange(1000, 1000 + n), "Label": label})
    signal = np.column_stack([latent + rng.normal(0, 0.3, n) for _ in range(2)])
    x_meta = np.column_stack([signal, rng.normal(size=(n, 2))])  # 2 cột tín hiệu, 2 cột nhiễu
    train = np.arange(n)
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=0).split(train, label))
    reps = [RepeatMeta(x_meta, np.zeros(n), np.zeros(n), folds)]  # 1 lần lặp x 3 fold cho nhanh
    setup = AblationSetup(full, train, train, 4, np.zeros(n), (0.5, 0.6))
    summary, per_fold = run_group_ablation(
        setup, reps, {"signal": np.array([0, 1]), "noise": np.array([2, 3])}
    )
    s = summary.set_index("group")
    assert s.index.tolist() == ["none", "signal", "noise"] and s.loc["none", "delta_auc"] == 0
    assert s.loc["signal", "delta_auc"] < -0.2 and s.loc["signal", "p_auc"] < 0.05
    assert abs(s.loc["noise", "delta_auc"]) < 0.03
    assert len(per_fold) == 3 * 3 and per_fold["auc"].notna().all()


def test_rejects_groups_that_point_outside_the_meta_matrix() -> None:
    n = 12
    full = pd.DataFrame({"id": np.arange(n), "Label": np.tile([1.0, 3.0, 5.0], 4)})
    rep = RepeatMeta(np.zeros((n, 3)), np.zeros(n), np.zeros(n), [])
    setup = AblationSetup(full, np.arange(n), np.arange(n), 3, np.zeros(n), (0.5, 0.6))
    with pytest.raises(ValueError, match="outside the 3-column meta matrix"):
        run_group_ablation(setup, [rep], {"static": np.array([2, 3])})


def test_compare_only_keeps_full_model_results_and_fold_identities(tmp_path, monkeypatch) -> None:
    rng = np.random.default_rng(16)
    n = 60
    labels = np.tile([1.0, 2.0, 4.0], n // 3)
    full = pd.DataFrame({"id": 700 + np.arange(n), "Label": labels, "venue": "kr"})
    train = np.arange(n)
    pool = np.arange(13, n)
    x_meta = np.column_stack([labels, rng.normal(size=n)])
    folds = list(StratifiedKFold(3, shuffle=True, random_state=42).split(train, labels))
    reps = [RepeatMeta(x_meta, np.zeros(n), np.zeros(n), folds)]
    setup = AblationSetup(full, train, pool, 2, np.zeros(n), (0.5, 0.6))
    groups = {"signal": np.array([0])}
    ens = (labels / 5, labels / 5)
    monkeypatch.setattr(
        ablation, "run_nested_cutoff_procedure", lambda *args: (0.6, 0.6, 0.6, 0.6, 0.01, [])
    )

    monkeypatch.setattr(ablation, "COMPARE_ONLY", False)
    ablation.run_analysis(setup, reps, ens, groups, str(tmp_path))
    names = ("analysis_meta.json", "oof_pool.csv", "oof_early.csv")
    artifacts = {name: (tmp_path / name).read_bytes() for name in names}
    expected = {
        name: pd.read_csv(tmp_path / name).query("group == 'none'").reset_index(drop=True)
        for name in ("ablation_groups.csv", "ablation_folds.csv")
    }

    monkeypatch.setattr(ablation, "COMPARE_ONLY", True)
    ablation.run_analysis(setup, reps, ens, groups, str(tmp_path))
    for name, table in expected.items():
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / name), table)
    assert artifacts == {name: (tmp_path / name).read_bytes() for name in names}

    meta = json.loads(artifacts["analysis_meta.json"])
    assert set(meta["fold_fingerprints"]) == {"0:0", "0:1", "0:2"}
    ref, ev = folds[0]
    rows = list(full[["id", "Label"]].itertuples(index=False, name=None))
    split = ([rows[i] for i in ref], [rows[i] for i in ev], np.isin(ev, pool).tolist())
    assert meta["fold_fingerprints"]["0:0"] == sha256(json.dumps(split).encode()).hexdigest()
