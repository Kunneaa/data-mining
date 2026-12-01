"""Reference selection for R42 can be checked without torch or competition data."""

import runpy
from pathlib import Path

import numpy as np
import pytest

_API = runpy.run_path(str(Path(__file__).parents[2] / "scripts" / "ft_references.py"))
fold_references = _API["fold_references"]
reference_order = _API["reference_order"]
title_groups = _API["title_groups"]


def test_references_use_only_child_training_rows_with_ties_and_duplicate_titles() -> None:
    groups = title_groups(["Ｆｏｏ\u00a0BAR", "B", " foo   bar ", "val", "D", "E", "test"])
    order = reference_order(np.ones((7, 2), dtype=np.float32))
    train = np.array([5, 2, 1, 0, 4])  # deliberately different from paper ID order
    refs = fold_references(order, groups, train)
    assert np.isin(refs, train).all()
    assert np.all(groups[refs] != groups[:, None])
    np.testing.assert_array_equal(refs[0], [1, 4, 5, 1])
    np.testing.assert_array_equal(refs[2], [1, 4, 5, 1])
    np.testing.assert_array_equal(refs[3], [0, 1, 2, 4])
    np.testing.assert_array_equal(refs[6], [0, 1, 2, 4])

    # A later child has a different reference set. Neither set survives into the other.
    next_train = np.array([0, 2, 3, 4, 5])
    next_refs = fold_references(order, groups, next_train)
    assert np.isin(next_refs, next_train).all()
    assert np.any(next_refs[6] == 3) and np.all(next_refs[6] != 1)


def test_nearest_reference_is_used_before_lower_paper_id() -> None:
    groups = title_groups(["opposite", "query", "orthogonal", "parallel"])
    embeddings = np.array([[-2, 0], [1, 0], [0, 3], [5, 0]], dtype=np.float32)
    refs = fold_references(reference_order(embeddings), groups, np.array([0, 2, 3]))
    np.testing.assert_array_equal(refs[1], [3, 2, 0, 3])


def test_no_valid_training_reference_is_an_error() -> None:
    groups = title_groups(["title", " TITLE ", "held evaluation title"])
    order = reference_order(np.eye(3, dtype=np.float32))
    with pytest.raises(ValueError, match="query row 0 has no non-duplicate training reference"):
        fold_references(order, groups, np.array([0, 1]))
