import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from paper_priority.modules.evaluation import compute_competition_metric

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "compare_holdout_sets.py"


def _write_run(folder, priorities, split_seed=42):
    folder.mkdir()
    ids = np.array([10, 20, 30, 40, 50], dtype="<i8")
    labels = np.array([1, 2, 3, 4, 5])
    priority = np.array(priorities)
    source = folder.parent / "train.csv"
    if not source.exists():
        pd.DataFrame({"id": ids, "Label": labels}).to_csv(source, index=False)
    ids_file = folder / "holdout_ids.csv"
    pd.DataFrame({"id": ids}).to_csv(ids_file, index=False)
    pd.DataFrame({"id": ids, "priority": priority}).to_csv(
        folder / "holdout_predictions.csv", index=False
    )
    rng = np.random.default_rng(split_seed)
    rows = []
    for sample in range(3):
        take = np.sort(rng.choice(len(ids), 3, replace=False))
        sample_hash = hashlib.sha256(ids[take].tobytes()).hexdigest()
        rows.append(
            (
                sample,
                sample_hash,
                *compute_competition_metric(labels[take], priority[take], ids[take]),
            )
        )
    samples = pd.DataFrame(rows, columns=["sample", "sample_ids_sha256", "score", "q", "r"])
    samples.to_csv(folder / "paired_splits.csv", index=False)
    prep = {
        "holdout_ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "train_target_sha256": "train",
        "cohort": "pool",
        "split_seed": split_seed,
        "extra_blocks": [],
    }
    meta = prep | {
        "seed": 42,
        "n_holdout": len(ids),
        "n_samples": len(samples),
        "sample_size": 3,
        "sample_mean": samples["score"].mean(),
        "sample_std": samples["score"].std(ddof=0),
        "kept": 4,
        "beta": 0,
        "keep": 0.8,
        "ft_block": "",
        "tune_extra": False,
    }
    prep["staged_sha256"] = {ids_file.name: hashlib.sha256(ids_file.read_bytes()).hexdigest()}
    (folder / "prepared.json").write_text(json.dumps(prep))
    (folder / "holdout_metrics.json").write_text(json.dumps(meta))


def _run(root, *extra):
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--run",
            f"f={root / 'f'}",
            "--run",
            f"wide={root / 'wide'}",
            "--baseline",
            "f",
            "--current",
            "f,wide",
            *extra,
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PAPER_PRIORITY_DATA_DIR": str(root)},
    )


def test_compare_locked_sets_uses_paired_max_and_counts_ties(tmp_path):
    _write_run(tmp_path / "f", [0, 1, 4, 3, 2])
    _write_run(tmp_path / "wide", [0, 2, 3, 4, 1])
    _write_run(tmp_path / "new", [0, 2, 3, 1, 4])
    done = _run(tmp_path, "--run", f"new={tmp_path / 'new'}", "--replacement", "f,new")
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    current = result["current"]
    assert current["mean_best"] == pytest.approx(0.84514392)
    assert current["sole_wins"] == {"f": 1, "wide": 1}
    assert current["tied_samples"] == 1
    assert current["vs_baseline"]["mean"] == pytest.approx(0.01428721)
    delta = result["replacement"]["vs_current"]
    assert delta["better"] == 2
    assert delta["worse"] == 1
    assert delta["mean"] == pytest.approx(-0.0006990531)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("cohort", "do not share a holdout"),
        ("sample", "sample IDs do not match"),
        ("score", "paired scores do not match"),
        ("source", "original training CSV does not match"),
        ("incomplete", "holdout_metrics.json"),
    ],
)
def test_compare_refuses_results_that_cannot_be_paired(tmp_path, change, error):
    _write_run(tmp_path / "f", [0, 1, 4, 3, 2])
    wide = tmp_path / "wide"
    _write_run(wide, [0, 2, 3, 4, 1], split_seed=43 if change == "cohort" else 42)
    if change in ("sample", "score"):
        path = wide / "paired_splits.csv"
        samples = pd.read_csv(path)
        if change == "sample":
            samples.loc[0, "sample_ids_sha256"] = "wrong"
        else:
            samples.loc[0, "score"] = 0.9
        samples.to_csv(path, index=False)
    if change == "incomplete":
        (wide / "holdout_metrics.json").unlink()
    if change == "source":
        source = tmp_path / "train.csv"
        source.write_text(source.read_text() + "60,5\n")
    done = _run(tmp_path)
    assert done.returncode == 2
    assert error in done.stderr


def test_compare_refuses_permuted_scores_with_same_summary(tmp_path):
    _write_run(tmp_path / "f", [0, 1, 4, 3, 2])
    wide = tmp_path / "wide"
    _write_run(wide, [0, 2, 3, 4, 1])
    path = wide / "paired_splits.csv"
    samples = pd.read_csv(path, float_precision="round_trip")
    samples["score"] = samples["score"].to_numpy()[::-1]
    samples.to_csv(path, index=False)

    done = _run(tmp_path)

    assert done.returncode == 2
    assert "paired scores do not match" in done.stderr
