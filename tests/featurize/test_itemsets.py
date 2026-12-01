"""Apriori tới 3 item và bảng đếm itemset theo lớp nhãn."""

import numpy as np
from scipy.sparse import csr_matrix

from paper_priority.modules.featurize import itemset_rule_table, mine_frequent_itemsets


def _matrix() -> csr_matrix:
    """24 giao dịch: item0 ở 10 dòng đầu, item1 ở 8, item2 ở 6 (đều <= 50%), item3 ở mọi dòng (100%)."""
    rows = np.arange(24)
    cols = [rows < 10, rows < 8, rows < 6, rows < 24]
    return csr_matrix(np.column_stack(cols).astype(float))


def test_apriori_counts_by_hand() -> None:
    found = dict(mine_frequent_itemsets(_matrix(), min_count=5))
    assert found == {
        (0,): 10,
        (1,): 8,
        (2,): 6,
        (0, 1): 8,
        (0, 2): 6,
        (1, 2): 6,
        (0, 1, 2): 6,
    }  # item3 có ở > 50% giao dịch nên bị bỏ


def test_apriori_respects_max_size_and_min_count() -> None:
    assert all(len(s) <= 2 for s, _ in mine_frequent_itemsets(_matrix(), 5, max_size=2))
    assert dict(mine_frequent_itemsets(_matrix(), 9)) == {(0,): 10}


def test_rule_table_counts_matching_rows_per_class() -> None:
    labels = np.array([5.0] * 6 + [1.0] * 18)
    table = itemset_rule_table(_matrix(), labels, min_count=5)
    rule = table[table["items"] == (0, 1, 2)].iloc[0]
    # itemset {0,1,2} có ở 6 dòng, đều nhãn 5
    assert (rule["count"], rule["hits_worth"], rule["hits_high"], rule["hits_neg"]) == (6, 6, 6, 0)
    single = table[table["items"] == (0,)].iloc[0]  # item0 ở 10 dòng: 6 nhãn 5 + 4 nhãn 1
    assert (single["count"], single["hits_worth"], single["hits_neg"]) == (10, 6, 4)
    assert set(table["size"]) == {1, 2, 3}


def test_ngrams_sharing_a_word_never_share_an_itemset() -> None:
    names = ["answer", "answer set", "set", "venue_kr"]
    rows = np.arange(24)
    x = csr_matrix(np.column_stack([rows < 10] * 4).astype(float))  # 4 item cùng có ở 10 dòng đầu
    found = dict(mine_frequent_itemsets(x, min_count=5, item_names=names))
    # "answer set" chung từ với "answer" và "set" -> không cặp/bộ ba nào chứa cả hai
    assert {(0, 1), (1, 2), (0, 1, 2), (0, 1, 3), (1, 2, 3)}.isdisjoint(found)
    assert found[(0, 2)] == 10  # "answer" và "set" rời nhau về từ
    assert found[(0, 2, 3)] == 10
    assert found[(1, 3)] == 10  # item venue không tách thành từ
    assert (0, 1, 2) in dict(mine_frequent_itemsets(x, min_count=5))  # không tên -> không ràng buộc
