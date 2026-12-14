"""Tích hợp: app.main chạy toàn bộ pipeline trên bộ dữ liệu tổng hợp (~6 s), ghi đủ sản phẩm."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import RepeatedStratifiedKFold

from paper_priority.app import main as app_main
from paper_priority.modules import training
from paper_priority.modules.datasets import TARGET_MIN_ID
from paper_priority.modules.featurize import embeddings
from paper_priority.modules.preprocessing import load_and_clean_data
from paper_priority.modules.reporting import figures
from paper_priority.modules.training import stacking
from paper_priority.modules.training.finetuned_block import AVG5S_ENCODERS

KEPT = ("rules",)  # một nhóm ablation trong test cho nhanh


# False: mặc định đã nộp; True: thêm phân tích đánh giá (PAPER_PRIORITY_ANALYSIS)
@pytest.mark.parametrize("analysis", [False, True])
def test_main_writes_a_valid_submission_and_report_artifacts(
    toy_raw_dir, tmp_path, monkeypatch, analysis
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(app_main, "DATA_DIR", str(toy_raw_dir))
    for module, name in (
        (stacking, "TABLES_DIR"),
        (stacking, "ARTIFACTS_DIR"),
        (figures, "FIGURES_DIR"),
        (embeddings, "ARTIFACTS_DIR"),
        (embeddings, "HF_HUB_DIR"),  # không có snapshot -> embedding 0 kèm cảnh báo, không cần mạng
    ):
        monkeypatch.setattr(module, name, str(out))
    monkeypatch.setattr(stacking, "EXTRA_BLOCKS", [])
    monkeypatch.setattr(stacking, "ANALYSIS", analysis)
    all_groups = training.feature_groups([])
    monkeypatch.setattr(stacking, "feature_groups", lambda *_: {k: all_groups[k] for k in KEPT})

    app_main.main()

    sub = pd.read_csv(out / "submission.csv")
    expected_ids = pd.read_csv(toy_raw_dir / "Submission.csv")["id"]
    assert sub.columns.tolist() == ["id", "priority"]
    assert sub["id"].tolist() == expected_ids.tolist()
    prio = sub["priority"].to_numpy()
    assert np.isfinite(prio).all() and (prio >= 0).all()
    kept = prio[prio > 0]
    assert 0 < len(kept) < len(prio)
    assert len(np.unique(kept)) == len(kept)
    assert kept.min() == 1.0 and kept.max() == 10.0
    for name in ("validation_summary", "association_rules", "cluster_profiles", "error_analysis"):
        assert (out / f"{name}.csv").exists()
    assert len(list(out.glob("fig*.png"))) == 4
    if analysis:
        abl = pd.read_csv(out / "ablation_groups.csv")
        assert abl["group"].tolist() == ["none", *KEPT]
        assert {"delta_auc", "p_auc", "delta_sim298", "p_score"} <= set(abl.columns)
        assert len(pd.read_csv(out / "ablation_folds.csv")) == 15 * (1 + len(KEPT))
        oof = pd.read_csv(out / "oof_pool.csv")
        assert oof.columns.tolist() == [
            "id", "pred_gain", "pred_worth", "sel_score", "is_frontmatter", "kept"
        ]  # fmt: skip
        assert (oof["id"] >= TARGET_MIN_ID).all() and 0 < oof["kept"].sum() < len(oof)
        meta = json.loads((out / "analysis_meta.json").read_text())
        assert {"beta", "keep", "nested_procedure", "nested_choices"} <= set(meta)
    else:
        assert not (out / "ablation_groups.csv").exists()


def _write_ft_cache(raw_dir, out, key: str) -> None:
    """Cache khối fine-tune cho đúng các fold 3x5 của pipeline; dự đoán = chính nhãn (hàng test: 0.5)."""
    full, _ = load_and_clean_data(
        str(raw_dir / "train.csv"), str(raw_dir / "Test.csv"), str(raw_dir / "Submission.csv")
    )
    train_idx = np.where(full["is_test"] == 0)[0]
    labels = full.loc[train_idx, "Label"].astype(int)
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=stacking.SEED).split(
        train_idx, full.loc[train_idx, "venue"] + "_" + labels.astype(str)
    )
    fold_of = np.full((3, len(full)), -1, dtype=np.int8)
    for j, (_, va_i) in enumerate(folds):
        fold_of[j // 5, train_idx[va_i]] = j % 5
    pred = np.full((3, len(full), 4), 0.5, dtype=np.float32)
    pred[:, train_idx] = labels.to_numpy()[:, None] > np.arange(1, 5)
    path = out / f"title_ft_{key}_s{stacking.SEED}.npz"
    targets = full.loc[train_idx, ["id", "Label"]].to_numpy(dtype="<i8")
    np.savez(
        path,
        ids=full["id"].to_numpy(),
        pred=pred,
        fold=fold_of,
        train_target_sha256=hashlib.sha256(targets.tobytes()).hexdigest(),
    )


@pytest.mark.parametrize("key", ["toy_ft", "ft_avg5s"])
def test_finetuned_block_switch_adds_the_block_to_the_meta_matrix(
    toy_raw_dir, tmp_path, monkeypatch, key
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(app_main, "DATA_DIR", str(toy_raw_dir))
    for module, name in (
        (stacking, "TABLES_DIR"),
        (stacking, "ARTIFACTS_DIR"),
        (figures, "FIGURES_DIR"),
        (embeddings, "ARTIFACTS_DIR"),
        (embeddings, "HF_HUB_DIR"),
    ):
        monkeypatch.setattr(module, name, str(out))
    monkeypatch.setattr(stacking, "EXTRA_BLOCKS", [])
    monkeypatch.setattr(stacking, "ANALYSIS", True)
    monkeypatch.setattr(stacking, "FT_KEYS", [key])
    monkeypatch.setattr(stacking, "SCIENCE_SCREEN", key == "ft_avg5s")
    kept = (f"extra:{key}", "static")
    all_groups = training.feature_groups([], [key])
    monkeypatch.setattr(stacking, "feature_groups", lambda *_: {k: all_groups[k] for k in kept})
    for member in AVG5S_ENCODERS if key == "ft_avg5s" else [key]:
        _write_ft_cache(toy_raw_dir, out, member)

    app_main.main()

    # khối đọc đúng cột, đúng hàng: dự đoán của cache là chính nhãn nên AUC riêng của khối bằng 1
    summary = pd.read_csv(out / "validation_summary.csv").set_index("model")
    assert summary.loc[f"Pillar3_4_{key}_Only", "worth_roc_auc"] == 1.0
    # ablation từ chối nhóm trỏ ra ngoài ma trận meta: chạy được nghĩa là 4 cột của khối đã vào ma trận
    abl = pd.read_csv(out / "ablation_groups.csv").set_index("group")
    assert abl.index.tolist() == ["none", *kept]
    assert abl.loc[f"extra:{key}", "n_cols"] == 4 and abl.loc["static", "n_cols"] == 8


def test_partner_blend_switch_is_off_by_default_and_rewrites_the_submission_when_on(
    toy_raw_dir, tmp_path, monkeypatch
) -> None:
    assert stacking.PARTNER_BLEND == ""
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(app_main, "DATA_DIR", str(toy_raw_dir))
    for module, name in (
        (stacking, "TABLES_DIR"),
        (stacking, "ARTIFACTS_DIR"),
        (figures, "FIGURES_DIR"),
        (embeddings, "ARTIFACTS_DIR"),
        (embeddings, "HF_HUB_DIR"),
    ):
        monkeypatch.setattr(module, name, str(out))
    monkeypatch.setattr(stacking, "EXTRA_BLOCKS", [])
    monkeypatch.setattr(stacking, "ANALYSIS", False)
    monkeypatch.setattr(stacking, "PARTNER_BLEND", "toy")
    calls = []

    def fake_blend(sub_out, labels, pool_priority, path):
        calls.append((labels, pool_priority, path))
        return sub_out.assign(priority=np.arange(len(sub_out), dtype=float))

    monkeypatch.setattr(stacking, "blend_with_partner", fake_blend)
    app_main.main()

    (labels, pool_priority, path) = calls[0]
    assert path == out / "toy_preds.npz"
    assert len(labels) == 80 and (pool_priority.index >= TARGET_MIN_ID).all()
    assert 0 < (pool_priority > 0).sum() < len(pool_priority)
    sub = pd.read_csv(out / "submission.csv")
    assert sub["priority"].tolist() == list(range(len(sub)))


@pytest.mark.parametrize(("keys", "partner"), [([], ""), (["ft_avg5s"], "pkg_v2")])
def test_science_requires_the_avg5s_stack_alone(monkeypatch, keys, partner) -> None:
    assert not stacking.SCIENCE_SCREEN
    monkeypatch.setattr(stacking, "SCIENCE_SCREEN", True)
    monkeypatch.setattr(stacking, "FT_KEYS", keys)
    monkeypatch.setattr(stacking, "PARTNER_BLEND", partner)
    with pytest.raises(ValueError, match="Science screening requires"):
        stacking.run_cv_and_predict(pd.DataFrame(), pd.DataFrame())
