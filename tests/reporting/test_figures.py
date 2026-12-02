"""Bốn hình báo cáo được ghi ra thư mục hình (không kiểm nội dung ảnh)."""

import numpy as np
import pandas as pd
import pytest

from paper_priority.modules.reporting import PoolPredictions, figures, generate_report_figures

FIGURE_NAMES = [
    "fig1_label_venue_distribution.png",
    "fig2_metric_sensitivity_curve.png",
    "fig3_pillars_ablation.png",
    "fig4_clusters_and_rules.png",
]


def _papers() -> pd.DataFrame:
    """100 bài train: mỗi venue của cuộc thi có đủ 5 mức nhãn."""
    venues = ["iclp", "lpnmr", "kr", "cav", "lics"]
    return pd.DataFrame(
        {
            "id": np.arange(600, 700),
            "venue": [venues[i % 5] for i in range(100)],
            "Label": [float(1 + (i // 5) % 5) for i in range(100)],
            "is_test": 0,
        }
    )


def _figure_inputs(full: pd.DataFrame) -> dict:
    rng = np.random.default_rng(0)
    y_val = rng.integers(1, 6, 60).astype(float)
    g = (y_val - 1) / 4 + rng.normal(0, 0.1, 60)
    summary = pd.DataFrame(
        {
            "model": ["Baseline_Recommend_All_Unranked", "Final_Ensemble_Calibrated"],
            "val_score_raw": [0.49, 0.60],
            "priv_298_mean": [0.49, 0.62],
            "priv_298_std": [0.02, 0.02],
            "worth_roc_auc": [0.5, 0.8],
        }
    )
    clusters = pd.DataFrame(
        {
            "cluster_id": [0, 1],
            "train_papers": [10, 12],
            "mean_label": [4.2, 1.8],
            "worthwhile_rate": [0.98, 0.49],
            "top_terms": ["answer set, set", "logic, order"],
        }
    )
    rules = pd.DataFrame(
        {
            "rule_group": ["top_high_priority_4_5", "top_do_not_read_1"],
            "itemset": ["answer & set", "proceedings"],
            "lift_high_4_5": [3.9, 0.0],
            "lift_do_not_read": [0.0, 2.8],
        }
    )
    pool = PoolPredictions(
        y_val, np.arange(60), g, 1 / (1 + np.exp(-4 * g)), np.zeros(60), beta=0.5, keep=0.56
    )
    return {
        "full": full,
        "pool": pool,
        "summary_df": summary,
        "cluster_df": clusters,
        "rules_df": rules,
    }


def test_writes_four_png_figures(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(figures, "FIGURES_DIR", str(tmp_path))
    generate_report_figures(**_figure_inputs(_papers()))
    names = sorted(p.name for p in tmp_path.glob("*.png"))
    assert names == FIGURE_NAMES
    assert all((tmp_path / n).read_bytes()[:4] == b"\x89PNG" for n in names)


@pytest.mark.parametrize(("column", "value"), [("venue", "iclp"), ("Label", 3.0)])
def test_figure_1_tolerates_a_missing_venue_or_label(tmp_path, monkeypatch, column, value) -> None:
    monkeypatch.setattr(figures, "FIGURES_DIR", str(tmp_path))
    papers = _papers()
    generate_report_figures(**_figure_inputs(papers[papers[column] != value]))
    assert sorted(p.name for p in tmp_path.glob("*.png")) == FIGURE_NAMES


def test_keep_curve_is_skipped_when_ems_decides_the_kept_set(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(figures, "FIGURES_DIR", str(tmp_path))
    monkeypatch.setattr(figures, "SELECT_EMS", True)
    generate_report_figures(**_figure_inputs(_papers()))
    names = sorted(p.name for p in tmp_path.glob("*.png"))
    assert "fig2_metric_sensitivity_curve.png" not in names and len(names) == 3
