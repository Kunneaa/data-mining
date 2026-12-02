"""Kiểm tra CLI so sánh ứng viên bằng bảng mô phỏng, không cần dữ liệu Kaggle."""

import json
import runpy
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "compare_runs.py"
FOLDS = [(r, f) for r in range(3) for f in range(5)]


def _write_run(root, name, seed, *, candidate=False):
    path = root / name
    tables = path / "tables"
    tables.mkdir(parents=True)
    # ΔAUC đúng ngưỡng 0.010, các fold đều dương và có một ít phương sai.
    auc = 0.815 if candidate else 0.805
    pd.DataFrame([{"group": "none", "auc": auc, "sim298": 0.6}]).to_csv(
        tables / "ablation_groups.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "group": "none",
                "repeat": r,
                "fold": f,
                "auc": auc + r * 0.0001 + (f * 0.0001 if candidate else 0),
                "score": 0.6,
            }
            for r, f in FOLDS
        ]
    ).to_csv(tables / "ablation_folds.csv", index=False)
    meta = {
        "seed": seed,
        "nested_procedure": [0.6],
        "fold_fingerprints": {
            f"{r}:{f}": sha256(f"{seed}:{r}:{f}".encode()).hexdigest() for r, f in FOLDS
        },
    }
    (tables / "analysis_meta.json").write_text(json.dumps(meta))
    return str(path)


@pytest.fixture
def runs(tmp_path):
    base = [_write_run(tmp_path, f"base{seed}", seed) for seed in (42, 43, 44)]
    cand = [_write_run(tmp_path, f"cand{seed}", seed, candidate=True) for seed in (42, 43, 44)]
    return base, cand


def _edit_meta(path, edit):
    file = Path(path) / "tables" / "analysis_meta.json"
    meta = json.loads(file.read_text())
    edit(meta)
    file.write_text(json.dumps(meta))


def _cli(base, cand, *mode):
    main = runpy.run_path(str(SCRIPT))["main"]
    return main([*mode, "--base", *base, "--cand", *cand])


def test_adr_pairs_matching_seeds_in_any_order_and_includes_effect_threshold(runs, capsys):
    base, cand = runs
    assert _cli(base, cand[::-1], "--tested", "39") == 0
    assert "ĐẠT (3/3 cặp" in capsys.readouterr().out


@pytest.mark.parametrize("mode", [(), ("--tested", "0"), ("--tested", "-1")])
def test_adr_requires_an_explicit_positive_number_of_tested_configurations(runs, mode):
    with pytest.raises(SystemExit) as exc:
        _cli(*runs, *mode)
    assert exc.value.code == 2


@pytest.mark.parametrize("keep", [1, 3])
def test_adr_rejects_missing_or_duplicate_seeds(runs, keep, capsys):
    base, cand = runs
    cand[-1] = cand[0]
    with pytest.raises(SystemExit) as exc:
        _cli(base[:keep], cand[:keep], "--tested", "39")
    assert exc.value.code == 2
    assert "đúng một lần chạy cho mỗi seed 42/43/44" in capsys.readouterr().err


@pytest.mark.parametrize("damage", ["missing", "duplicate", "nonfinite"])
def test_adr_rejects_incomplete_or_invalid_auc_folds(runs, damage, capsys):
    base, cand = runs
    file = Path(cand[0]) / "tables" / "ablation_folds.csv"
    folds = pd.read_csv(file)
    if damage == "missing":
        folds = folds.iloc[1:]
    elif damage == "duplicate":
        folds.iloc[-1] = folds.iloc[0]
    else:
        folds.loc[0, "auc"] = float("inf")
    folds.to_csv(file, index=False)
    with pytest.raises(SystemExit) as exc:
        _cli(base, cand, "--tested", "39")
    assert exc.value.code == 2
    assert "fold" in capsys.readouterr().err


def test_adr_rejects_fold_fingerprint_mismatch_with_same_seed(runs, capsys):
    base, cand = runs
    _edit_meta(cand[0], lambda m: m["fold_fingerprints"].update({"0:0": "0" * 64}))
    with pytest.raises(SystemExit) as exc:
        _cli(base, cand, "--tested", "39")
    assert exc.value.code == 2
    assert "dấu vân tay fold không khớp" in capsys.readouterr().err


def test_old_outputs_can_only_produce_descriptive_comparison(runs, capsys):
    base, cand = runs
    for path in (base[0], cand[0]):
        _edit_meta(path, lambda m: m.pop("fold_fingerprints"))
    with pytest.raises(SystemExit) as exc:
        _cli(base, cand, "--tested", "39")
    assert exc.value.code == 2
    assert "--descriptive" in capsys.readouterr().err
    assert _cli(base[:1], cand[:1], "--descriptive") == 0
    out = capsys.readouterr().out
    assert "So sánh mô tả" in out and "ĐẠT" not in out


def test_adr_returns_failure_when_valid_inputs_miss_the_thresholds(runs, capsys):
    base, _ = runs
    assert _cli(base, base, "--tested", "39") == 1
    assert "KHÔNG ĐẠT (0/3 cặp" in capsys.readouterr().out


def _score_only_candidate(root, seed):
    """Cùng AUC với mốc (g, w không đổi), chỉ điểm cuộc thi theo fold và sim298 tăng."""
    path = Path(_write_run(root, f"cand{seed}", seed))
    base_auc = 0.805
    pd.DataFrame([{"group": "none", "auc": base_auc, "sim298": 0.61}]).to_csv(
        path / "tables" / "ablation_groups.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "group": "none",
                "repeat": r,
                "fold": f,
                "auc": base_auc + r * 0.0001,
                "score": 0.61 + f * 0.0001,
            }
            for r, f in FOLDS
        ]
    ).to_csv(path / "tables" / "ablation_folds.csv", index=False)
    return str(path)


def test_p_on_score_accepts_a_candidate_that_only_changes_the_selected_set(tmp_path, capsys):
    base = [_write_run(tmp_path, f"base{seed}", seed) for seed in (42, 43, 44)]
    cand = [_score_only_candidate(tmp_path, seed) for seed in (42, 43, 44)]
    assert _cli(base, cand, "--tested", "54") == 1  # p trên AUC: hiệu bằng 0 → bị chặn
    assert _cli(base, cand, "--p-on", "score", "--tested", "54") == 0
    assert "p score hai phía" in capsys.readouterr().out
