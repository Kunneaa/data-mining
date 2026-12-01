"""Hình 5: cụm chủ đề + luật 2–3 item có ích, ghi một PNG (không kiểm nội dung ảnh)."""

import pandas as pd
import pytest

from paper_priority.modules.reporting import export_dm_figure

TOPICS = pd.DataFrame(
    {
        "train_papers": [10, 20],
        "worthwhile_rate": [0.9, 0.4],
        "top_terms": [
            "answer, set, answer set, set programming",
            "model, checking, model checking",
        ],
    }
)


def _rules(groups: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "itemset": [f"a{i} & b{i}" for i in range(len(groups))],
            "count": [12] * len(groups),
            "conf_high_4_5": [1.0 if g.startswith("top_high") else 0.0 for g in groups],
            "lift_high_4_5": [4.0 if g.startswith("top_high") else 0.0 for g in groups],
            "conf_do_not_read": [1.0 if g.endswith("_1") else 0.0 for g in groups],
            "lift_do_not_read": [2.5 if g.endswith("_1") else 0.0 for g in groups],
            "rule_group": groups,
        }
    )


@pytest.mark.parametrize(
    "groups",
    [["top_high_priority_4_5", "top_do_not_read_1"], ["top_high_priority_4_5"]],  # nhóm y=1 rỗng
)
def test_writes_a_png(tmp_path, groups) -> None:
    out = tmp_path / "fig5.png"
    export_dm_figure(TOPICS, _rules(groups), str(out))
    assert out.read_bytes()[:4] == b"\x89PNG"
