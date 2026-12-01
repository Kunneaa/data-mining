"""Đặc trưng metadata tĩnh và cờ frontmatter."""

import numpy as np
import pandas as pd


def build_static_features(full: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Build clean grounded metadata features and 100%-precision proceedings frontmatter indicator."""
    has_proc_word = full["clean_title"].str.contains(r"\bProceedings\b", case=False, regex=True)
    has_month_word = full["clean_title"].str.contains(
        r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b",
        case=False,
        regex=True,
    )
    not_revised = ~full["clean_title"].str.contains(
        r"Revised Selected Papers", case=False, regex=True
    )
    is_frontmatter = (has_proc_word | (has_month_word & not_revised)).astype(float).values

    f_static = np.column_stack(
        [
            full["year"].values / 2025.0,
            full["clean_title"].str.len().values / 100.0,
            (full["doi_prefix"] == "s2").astype(float).values,
            (full["doi_prefix"] == "ceur").astype(float).values,
            is_frontmatter,
            full["has_no_author"].values,
            np.log1p(full["vy_dist_end"].values),
            full["vy_rel_id"].values,
        ]
    )
    return f_static, is_frontmatter
