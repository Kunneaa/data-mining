"""Cụm chủ đề trên tiêu đề thuần."""

import numpy as np

from paper_priority.modules.featurize import TOPIC_KS, build_topic_clusters


def test_topic_clusters_shape_deterministic_and_title_only(toy) -> None:
    full, _ = toy
    labels, vec, x_title = build_topic_clusters(full["clean_title"])
    assert labels.shape == (len(full), len(TOPIC_KS))
    assert [len(np.unique(labels[:, i])) for i in range(len(TOPIC_KS))] == list(TOPIC_KS)
    np.testing.assert_array_equal(labels, build_topic_clusters(full["clean_title"])[0])
    vocab = set(vec.get_feature_names_out())
    assert not vocab & {
        "kr",
        "cav",
        "lics",
        "lpnmr",
        "iclp",
        "1007",
        "24963",
    }  # không token venue/DOI
    assert x_title.shape[0] == len(full)
