"""The outer evaluation grades held labels only after predictions and cutoff are frozen."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PUT = Path(__file__).resolve().parents[2] / "scripts" / "outer_validation.py"


def _run(source, caches, out, *args, ft_block=""):
    env = dict(
        os.environ,
        PAPER_PRIORITY_ARTIFACTS_DIR=str(caches),
        PAPER_PRIORITY_DATA_DIR=str(source),
        PAPER_PRIORITY_EXTRA_BLOCKS="e5_large_t",
        PAPER_PRIORITY_FT_BLOCK=ft_block,
        PAPER_PRIORITY_KEEP="",
        PAPER_PRIORITY_SEED="42",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    return subprocess.run(
        [
            sys.executable,
            str(PUT),
            "--output",
            str(out),
            "--holdout-size",
            "20",
            "--sample-size",
            "10",
            "--n-samples",
            "4",
            *args,
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _make_caches(caches: Path, papers: pd.DataFrame) -> None:
    caches.mkdir(parents=True)
    ids = np.append(papers["id"].to_numpy()[::-1], 5000)
    features = np.random.default_rng(0).normal(size=(len(ids), 8)).astype(np.float32)
    np.savez(caches / "title_embeddings_cache.npz", ids=ids, emb_minilm=features, emb_bge=features)
    np.savez(caches / "title_emb_e5_large_t.npz", ids=ids, emb=features)


def test_fixed_outer_fold_predictions_and_cutoff_ignore_held_out_labels(toy_raw_dir, tmp_path):
    papers = pd.read_csv(toy_raw_dir / "train.csv")
    source, caches = tmp_path / "source", tmp_path / "source-cache"
    source.mkdir()
    # Deliberately provide only train.csv. The real Test.csv is outside this protocol.
    papers.to_csv(source / "train.csv", index=False)
    _make_caches(caches, papers)
    first = tmp_path / "first"
    done = _run(source, caches, first)
    assert done.returncode == 0, done.stderr
    chosen = first / "holdout_ids.csv"
    first_metrics = json.loads((first / "holdout_metrics.json").read_text())
    held = papers["id"].isin(pd.read_csv(chosen)["id"])
    assert held.sum() == 20
    assert "Label" not in pd.read_csv(first / "data" / "raw" / "Test.csv")
    assert (
        pd.read_csv(first / "data" / "raw" / "train.csv")["id"].isin(papers.loc[held, "id"]).sum()
        == 0
    )
    with np.load(first / "artifacts" / "title_emb_e5_large_t.npz") as extra:
        np.testing.assert_array_equal(extra["ids"], papers["id"])
    papers.loc[held, "Label"] = 6 - papers.loc[held, "Label"]
    papers.to_csv(source / "train.csv", index=False)
    second = tmp_path / "second"
    done = _run(source, caches, second, "--holdout-ids", str(chosen))
    assert done.returncode == 0, done.stderr
    second_metrics = json.loads((second / "holdout_metrics.json").read_text())
    for key in ("beta", "keep", "holdout_ids_sha256", "train_target_sha256"):
        assert first_metrics[key] == second_metrics[key]
    assert first_metrics["score"] != second_metrics["score"]
    assert (first / "holdout_predictions.csv").read_bytes() == (
        second / "holdout_predictions.csv"
    ).read_bytes()
    before = pd.read_csv(first / "paired_splits.csv")
    after = pd.read_csv(second / "paired_splits.csv")
    np.testing.assert_array_equal(before["sample_ids_sha256"], after["sample_ids_sha256"])
    assert not np.array_equal(before["score"], after["score"])


def test_scored_holdout_can_be_read_by_the_set_comparison(toy_raw_dir, tmp_path):
    caches, out = tmp_path / "source-cache", tmp_path / "outer"
    _make_caches(caches, pd.read_csv(toy_raw_dir / "train.csv"))
    done = _run(toy_raw_dir, caches, out)
    assert done.returncode == 0, done.stderr
    compared = subprocess.run(
        [
            sys.executable,
            str(PUT.with_name("compare_holdout_sets.py")),
            "--run",
            f"e5={out}",
            "--baseline",
            "e5",
            "--current",
            "e5",
            "--source-train",
            str(toy_raw_dir / "train.csv"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compared.returncode == 0, compared.stderr
    config = json.loads(compared.stdout)["member_configs"]["e5"]
    assert config["extra_blocks"] == ["e5_large_t"]


def test_preparation_can_resume_and_rejects_wrong_finetune_fingerprint(toy_raw_dir, tmp_path):
    caches = tmp_path / "source-cache"
    papers = pd.read_csv(toy_raw_dir / "train.csv")
    _make_caches(caches, papers)
    out = tmp_path / "outer"
    prepare = _run(toy_raw_dir, caches, out, "--prepare-only", ft_block="bge_small_ft")
    assert prepare.returncode == 0, prepare.stderr
    missing = _run(toy_raw_dir, caches, out, ft_block="bge_small_ft")
    assert missing.returncode != 0
    assert "Missing holdout fine-tune cache" in missing.stderr
    np.savez(
        out / "artifacts" / "title_ft_bge_small_ft_s42.npz",
        ids=papers["id"],
        train_target_sha256="incorrect",
    )
    incorrect = _run(toy_raw_dir, caches, out, ft_block="bge_small_ft")
    assert incorrect.returncode != 0
    assert "not built on this training subset" in incorrect.stderr
    assert not (out / "pipeline.log").exists()


def test_preparation_can_retry_after_missing_cache_and_hold_out_all_early_rows(
    toy_raw_dir, tmp_path
):
    caches = tmp_path / "source-cache"
    out = tmp_path / "outer"
    missing = _run(toy_raw_dir, caches, out, "--prepare-only", "--early-only")
    assert missing.returncode != 0
    assert "Required reference embedding cache missing" in missing.stderr
    assert not list(out.iterdir())
    papers = pd.read_csv(toy_raw_dir / "train.csv")
    _make_caches(caches, papers)
    done = _run(toy_raw_dir, caches, out, "--prepare-only", "--early-only")
    assert done.returncode == 0, done.stderr
    assert json.loads((out / "prepared.json").read_text())["cohort"] == "early"
    assert pd.read_csv(out / "holdout_ids.csv")["id"].tolist() == list(range(700, 713, 2))
    assert (pd.read_csv(out / "data" / "raw" / "train.csv")["id"] >= 713).all()


def test_rerun_after_failed_pipeline_keeps_earlier_logs(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("outer_validation_under_test", PUT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "outer"
    (out / "artifacts").mkdir(parents=True)
    (out / "pipeline.log").write_text("second attempt failed\n")
    (out / "pipeline.failed-1.log").write_text("first attempt failed\n")

    def fake_run(cmd, env, stdout, stderr, check):
        stdout.write("Calibrated Private-Target Config: beta=0.25, keep_ratio=0.56\n")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module, "KEEP_OVERRIDE", None)
    assert module._predict(out) == (0.25, 0.56)
    assert (out / "pipeline.failed-1.log").read_text() == "first attempt failed\n"
    assert (out / "pipeline.failed-2.log").read_text() == "second attempt failed\n"
    assert "beta=0.25" in (out / "pipeline.log").read_text()


def test_train_fraction_keeps_holdout_and_nested_stratified_training_subset(toy_raw_dir, tmp_path):
    papers = pd.read_csv(toy_raw_dir / "train.csv")
    caches = tmp_path / "source-cache"
    _make_caches(caches, papers)
    full = tmp_path / "full"
    assert _run(toy_raw_dir, caches, full, "--prepare-only").returncode == 0
    held = full / "holdout_ids.csv"
    staged = {}
    for fraction in ("0.5", "0.7"):
        out = tmp_path / fraction
        args = ["--holdout-ids", str(held), "--train-fraction", fraction]
        done = _run(toy_raw_dir, caches, out, *args, *(["--prepare-only"] * (fraction == "0.7")))
        assert done.returncode == 0, done.stderr
        assert (out / "holdout_ids.csv").read_bytes() == held.read_bytes()
        staged[fraction] = pd.read_csv(out / "data" / "raw" / "train.csv")
        prepared = json.loads((out / "prepared.json").read_text())
        assert prepared["train_fraction"] == float(fraction)
        assert prepared["n_train"] == len(staged[fraction])
        rows = np.sort(np.append(staged[fraction]["id"], pd.read_csv(held)["id"]))
        with np.load(out / "artifacts" / "title_embeddings_cache.npz") as cache:
            np.testing.assert_array_equal(cache["ids"], rows)
    remaining = pd.read_csv(full / "data" / "raw" / "train.csv")
    strata = ["venue", "Label"]
    expected = np.maximum(1, np.floor(remaining.groupby(strata).size() * 0.5 + 0.5))
    pd.testing.assert_series_equal(
        staged["0.5"].groupby(strata).size(), expected.astype(int), check_names=False
    )
    assert staged["0.5"]["id"].isin(staged["0.7"]["id"]).all()
    assert staged["0.7"]["id"].isin(remaining["id"]).all()
    assert len(staged["0.5"]) < len(staged["0.7"]) < len(remaining)
    metrics = json.loads((tmp_path / "0.5" / "holdout_metrics.json").read_text())
    assert metrics["n_holdout"] == 20 and metrics["train_fraction"] == 0.5
    for other in ([], ["--train-fraction", "0.5"]):
        mixed = _run(toy_raw_dir, caches, tmp_path / "0.7", "--holdout-ids", str(held), *other)
        assert mixed.returncode != 0
        assert "Prepared cohort or embedding configuration differs" in mixed.stderr
    whole = tmp_path / "whole"
    args = ["--holdout-ids", str(held), "--train-fraction", "1", "--prepare-only"]
    assert _run(toy_raw_dir, caches, whole, *args).returncode == 0
    assert (whole / "prepared.json").read_bytes() == (full / "prepared.json").read_bytes()
    invalid = _run(toy_raw_dir, caches, tmp_path / "bad", "--train-fraction", "0")
    assert invalid.returncode != 0
    assert "--train-fraction must be in (0, 1]" in invalid.stderr
