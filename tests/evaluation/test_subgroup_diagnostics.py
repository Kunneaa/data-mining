"""Bảng theo mức nhãn của scripts/subgroup_diagnostics.py, trên pool nhỏ tính tay."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "subgroup_diagnostics.py"


def _load():
    spec = importlib.util.spec_from_file_location("subgroup_diagnostics", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_label_level_table_counts_and_pairwise_auc():
    pool = pd.DataFrame(
        {
            "Label": [1, 1, 1, 2, 2, 5, 5],
            "pred_worth": [0.1, 0.3, 0.6, 0.2, 0.7, 0.8, 0.9],
            "kept": [0, 0, 1, 0, 1, 1, 1],
        }
    )
    table = _load().label_level_table(pool).set_index("label")

    assert list(table.index) == [1, 2, 5]
    assert table.loc[1, "n"] == 3 and table.loc[1, "excluded"] == 2
    assert pd.isna(table.loc[1, "auc_vs_label1"])
    # nhãn 2 so với nhãn 1: 4 trong 6 cặp xếp đúng (0.2 > 0.1; 0.7 > cả ba)
    assert table.loc[2, "auc_vs_label1"] == pytest.approx(4 / 6, abs=1e-4)
    assert table.loc[2, "kept"] == pytest.approx(0.5)
    assert table.loc[5, "auc_vs_label1"] == pytest.approx(1.0)
    assert table.loc[5, "mean_pred_worth"] == pytest.approx(0.85)


def test_exclusion_oracle_fixes_only_the_requested_boundary():
    pool = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "Label": [1, 2, 3, 1, 5],
            "pred_gain": [0.9, 0.1, 0.5, 0.2, 0.8],
            "kept": [1, 0, 0, 0, 1],
        }
    )
    table = _load().exclusion_oracle(pool).set_index("policy")

    # bài nộp: giữ id 1 (nhãn 1) và id 5 (nhãn 5); R = 1/3
    assert table.loc["submitted", "kept"] == pytest.approx(0.4)
    assert table.loc["submitted", "r"] == pytest.approx(1 / 3, abs=1e-4)
    # sửa ranh giới 1↔2: bỏ id 1, giữ id 2; id 3 (nhãn 3) vẫn bị loại như bài nộp
    assert table.loc["oracle 1 vs 2", "kept"] == pytest.approx(0.4)
    assert table.loc["oracle 1 vs 2", "r"] == pytest.approx(2 / 3, abs=1e-4)
    # đúng hết: giữ đúng 3 bài y > 1
    assert table.loc["oracle exclusion", "r"] == pytest.approx(1.0)
    assert table.loc["oracle exclusion", "kept"] == pytest.approx(0.6)
