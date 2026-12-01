"""Biểu diễn không giám sát (TF-IDF, SVD + phân cụm, đồng tác giả, giao dịch) và đặc trưng tĩnh."""

import numpy as np
import pandas as pd

from paper_priority.modules.featurize import (
    build_static_features,
    build_unsupervised_representations,
)


def test_representations_shapes_and_cluster_columns(toy) -> None:
    full, reps = toy
    n = len(full)
    assert {"A_mat", "A_norm", "C_mat", "X_text", "S_text", "X_svd", "X_trans"} <= set(reps)
    assert reps["X_svd"].shape == (n, 32)
    assert reps["S_text"].shape == (n, n)
    assert not np.diag(reps["S_text"]).any()
    assert reps["X_trans"].shape[1] == len(reps["trans_item_names"])
    assert {"venue_kr", "venue_cav"} <= set(reps["trans_item_names"])
    for col, k in (("cluster_km12", 12), ("cluster_km25", 25), ("cluster_agg15", 15)):
        assert full[col].nunique() == k  # hàm ghi thêm cột cụm vào `full`


def test_representations_are_deterministic(toy) -> None:
    full, _ = toy
    again = full.drop(columns=["cluster_km12", "cluster_km25", "cluster_agg15"]).copy()
    build_unsupervised_representations(again)
    for col in ("cluster_km12", "cluster_km25", "cluster_agg15"):
        np.testing.assert_array_equal(again[col].values, full[col].values)


def test_static_features_and_frontmatter_flag() -> None:
    frame = pd.DataFrame(
        {
            "clean_title": [
                "Proceedings of the 1st Workshop on Logic.",
                "KR 2020, Rhodes, Greece, September 12-18, 2020.",
                "LPNMR 2019, Revised Selected Papers, June 3-7.",
                "Answer Set Programming Made Simple.",
            ],
            "year": [2020, 2020, 2019, 2021],
            "doi_prefix": ["s2", "10.24963", "ceur", "10.1007"],
            "has_no_author": [1.0, 0.0, 0.0, 0.0],
            "vy_dist_end": [0, 3, 1, 7],
            "vy_rel_id": [1.0, 0.5, 0.0, 0.25],
        }
    )
    f_static, is_frontmatter = build_static_features(frame)
    assert is_frontmatter.tolist() == [1.0, 1.0, 0.0, 0.0]
    assert f_static.shape == (4, 8)
    assert f_static[:, 2].tolist() == [1.0, 0.0, 0.0, 0.0]  # cờ Semantic Scholar
    assert f_static[:, 3].tolist() == [0.0, 0.0, 1.0, 0.0]  # cờ CEUR
