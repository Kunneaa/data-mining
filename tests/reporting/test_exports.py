"""Bảng luật kết hợp và hồ sơ cụm cho báo cáo."""

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from paper_priority.modules.reporting import (
    export_cluster_profiles,
    export_itemset_rules,
    export_top_association_rules,
)


def test_association_rules_confidence_and_lift(tmp_path) -> None:
    labels = np.array([5.0] * 20 + [1.0] * 20)
    a = np.r_[np.ones(20), np.zeros(20)]  # chỉ có ở bài nhãn 5
    b = np.r_[np.zeros(20), np.ones(20)]  # chỉ có ở bài nhãn 1
    c = np.r_[np.ones(10), np.zeros(30)]  # cùng xuất hiện với a ở 10 bài
    x_trans = csr_matrix(np.column_stack([a, b, c]))
    out = tmp_path / "rules.csv"
    rules = export_top_association_rules(
        pd.DataFrame({"Label": labels}), x_trans, ["a", "b", "c"], np.arange(40), str(out)
    )
    assert out.exists()
    by_item = rules.drop_duplicates("itemset").set_index("itemset")
    assert by_item.loc["a", "conf_high_4_5"] == 1.0
    assert by_item.loc["a", "lift_high_4_5"] == pytest.approx(2.0)  # 1 / P(y>=4) = 1 / 0.5
    assert by_item.loc["b", "conf_do_not_read"] == 1.0
    assert by_item.loc["a & c", "count"] == 10
    assert set(rules["rule_group"]) == {
        "top_high_priority_4_5",
        "top_worthwhile_2_5",
        "top_do_not_read_1",
    }


def test_cluster_profiles_summarise_train_labels(tmp_path) -> None:
    titles = [
        "answer set solver",
        "answer set grounding",
        "answer sets",
        "model checking",
        "model checker",
    ]
    full = pd.DataFrame(
        {
            "cluster_km12": [0, 0, 0, 1, 1],
            "is_test": [0, 0, 1, 0, 0],
            "Label": [5.0, 4.0, np.nan, 1.0, 2.0],
        }
    )
    vec = TfidfVectorizer()
    x_word = vec.fit_transform(titles)
    prof = export_cluster_profiles(full, vec, x_word, str(tmp_path / "clusters.csv"))
    assert prof["cluster_id"].tolist() == [0, 1]  # sắp theo nhãn TB giảm dần
    first = prof.iloc[0]
    assert (first.total_papers, first.train_papers, first.test_papers) == (3, 2, 1)
    assert first.mean_label == pytest.approx(4.5)
    assert first.high_priority_rate == pytest.approx(1.0)
    assert prof.iloc[1].worthwhile_rate == pytest.approx(0.5)
    assert "answer" in first.top_terms
    renamed = full.rename(columns={"cluster_km12": "topic_km12"})
    again = export_cluster_profiles(
        renamed, vec, x_word, str(tmp_path / "topics.csv"), cluster_col="topic_km12"
    )
    pd.testing.assert_frame_equal(again, prof)


def test_itemset_rules_keep_only_productive_multi_item_rules(tmp_path) -> None:
    labels = np.array([5.0] * 10 + [1.0] * 10)  # nền 0.5 cho cả ba lớp
    count = np.array([12, 12, 10, 10, 10, 10, 10])
    hits = np.array([8, 8, 5, 10, 6, 7, 10])  # số dòng khớp có nhãn 5
    rules = pd.DataFrame(
        {
            "items": [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)],
            "size": [1, 1, 1, 2, 2, 2, 3],
            "count": count,
            "hits_worth": hits,
            "hits_high": hits,
            "hits_neg": count - hits,
        }
    )
    out = tmp_path / "itemsets.csv"
    top = export_itemset_rules(rules, ["a", "b", "c"], labels, str(out))
    assert out.exists()
    # {a,b}: 10/10 vượt a, b (8/12) và nền -> có ích; {a,c} 0.6 < a; {b,c} chỉ hơn b 0.033 < 0.05;
    # {a,b,c} = {a,b} -> không thêm gì; luật y=1 không cái nào vượt nền 0.5
    assert top["itemset"].tolist() == ["a & b", "a & b"]
    assert top["rule_group"].tolist() == ["top_high_priority_4_5", "top_worthwhile_2_5"]
    first = top.iloc[0]
    assert first["conf_high_4_5"] == 1.0
    assert first["lift_high_4_5"] == pytest.approx(2.0)
    assert first["support"] == pytest.approx(0.5)
    assert first["improvement"] == pytest.approx(1 / 3, abs=1e-4)
