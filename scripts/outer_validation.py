"""Chấm pipeline trên holdout ngoài, tách nhãn holdout khỏi huấn luyện và chọn cutoff.

Chạy từ gốc repo, ví dụ:
  uv run --env-file configs/e5large-keep056.env python scripts/outer_validation.py --output /tmp/e5-check

Chạy lại với --holdout-ids /tmp/e5-check/holdout_ids.csv để dùng đúng các bài đó.
Dùng --early-only để giữ riêng toàn bộ bài id < 713 thay cho holdout phân tầng trên pool.
Dùng --train-fraction F (learning curve) để chỉ giữ tỉ lệ F của phần train sau khi tách holdout,
lấy mẫu phân tầng venue × nhãn với seed 0; holdout không đổi và mẫu lồng nhau giữa các mức F.
Với khối fine-tune, chạy --prepare-only rồi dựng cache bằng build_ft_title_oof.py
với PAPER_PRIORITY_DATA_DIR=<output>/data/raw và PAPER_PRIORITY_ARTIFACTS_DIR=<output>/artifacts.
Sau đó chạy lại lệnh ban đầu. Cache phải được huấn luyện trên chính train.csv đã lọc.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from paper_priority.modules.datasets import TARGET_MIN_ID
from paper_priority.modules.evaluation import compute_competition_metric
from paper_priority.shared.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    EXTRA_BLOCKS,
    FT_BLOCK,
    KEEP_OVERRIDE,
    SEED,
    TUNE_EXTRA_BLOCKS,
)

REPO = Path(__file__).resolve().parent.parent
CORE_CACHE = "title_embeddings_cache.npz"
STAGED_FILES = ("train.csv", "Test.csv", "Submission.csv")
CUTOFF = re.compile(r"Calibrated Private-Target Config: beta=([\d.]+), keep_ratio=([\d.]+)")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ids_sha256(ids: np.ndarray) -> str:
    return _sha256(np.asarray(ids, dtype="<i8").tobytes())


def _train_target_sha256(train: pd.DataFrame) -> str:
    return _ids_sha256(train[["id", "Label"]].to_numpy())


def _split_papers(
    papers: pd.DataFrame, args: argparse.Namespace
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if papers["id"].duplicated().any() or papers["id"].isna().any():
        raise ValueError("train.csv must have unique, non-missing IDs")
    if args.early_only:
        early = papers["id"] < TARGET_MIN_ID
        if not early.any() or early.all():
            raise ValueError("Early holdout requires both early papers and target-pool papers")
        return papers.loc[~early], papers.loc[early]
    pool = papers[papers["id"] >= TARGET_MIN_ID]
    if args.holdout_ids is None:
        strat = pool["venue"] + "_" + pool["Label"].astype(int).astype(str)
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=args.holdout_size, random_state=args.split_seed
        )
        _, idx = next(splitter.split(pool, strat))
        ids = pool.iloc[idx]["id"]
    else:
        ids = pd.read_csv(args.holdout_ids)["id"]
        if (
            ids.empty
            or len(ids) >= len(pool)
            or ids.duplicated().any()
            or not ids.isin(pool["id"]).all()
        ):
            raise ValueError("Holdout IDs must be unique and present in the target pool")
    hide = papers["id"].isin(ids)
    return papers.loc[~hide], papers.loc[hide]


def _subsample_train(train: pd.DataFrame, fraction: float) -> pd.DataFrame:
    """Keep about `fraction` of every venue × label stratum, at least one row each.

    One seed-0 permutation ranks rows inside each stratum, so a smaller fraction keeps
    a subset of the rows a larger one keeps.
    """
    if fraction == 1.0:
        return train
    strat = train["venue"] + "_" + train["Label"].astype(int).astype(str)
    order = np.random.default_rng(0).permutation(len(train))
    rank = pd.Series(order, index=train.index).groupby(strat).rank(method="first") - 1
    size = strat.map(strat.value_counts())
    keep = np.maximum(1, np.floor(size * fraction + 0.5))
    return train.loc[rank < keep]


def _stage_inputs(raw: Path, train: pd.DataFrame, holdout: pd.DataFrame) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    train.to_csv(raw / "train.csv", index=False)
    holdout[["id", "title", "venue", "year", "authors", "doi"]].to_csv(
        raw / "Test.csv", index=False
    )
    holdout[["id"]].assign(priority=0).to_csv(raw / "Submission.csv", index=False)


def _stage_embedding(source: Path, dest: Path, ids: np.ndarray, fields: tuple[str, ...]) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Required reference embedding cache missing: {source}")
    with np.load(source) as cache:
        pos = pd.Index(cache["ids"]).get_indexer(ids)
        if (pos < 0).any():
            raise ValueError(f"Reference cache lacks some cohort IDs: {source}")
        arrays = {name: cache[name][pos] for name in fields}
    if "has" in arrays and not arrays["has"].any():
        raise ValueError(f"No external embedding rows for this cohort: {source}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, ids=ids, **arrays)


def _stage_embeddings(dest: Path, ids: np.ndarray) -> None:
    source = Path(ARTIFACTS_DIR)
    _stage_embedding(source / CORE_CACHE, dest / CORE_CACHE, ids, ("emb_minilm", "emb_bge"))
    for key in EXTRA_BLOCKS:
        if not re.fullmatch(r"[a-z0-9_]+", key):
            raise ValueError(f"Invalid embedding key: {key!r}")
        external = Path("external") / f"{key}.npz"
        if (source / external).exists():
            _stage_embedding(source / external, dest / external, ids, ("emb", "has"))
        else:
            title = f"title_emb_{key}.npz"
            _stage_embedding(source / title, dest / title, ids, ("emb",))


def _stage_ft_cache(
    dest: Path, source: Path | None, ids: np.ndarray, target_fingerprint: str
) -> None:
    if not FT_BLOCK:
        if source is not None:
            raise ValueError("--ft-cache requires PAPER_PRIORITY_FT_BLOCK")
        return
    if not re.fullmatch(r"[a-z0-9_]+", FT_BLOCK):
        raise ValueError(f"Invalid fine-tune block key: {FT_BLOCK!r}")
    dest = dest / f"title_ft_{FT_BLOCK}_s{SEED}.npz"
    source = source or dest
    if not source.is_file():
        raise FileNotFoundError(
            f"Missing holdout fine-tune cache: {source}. Run --prepare-only and build it "
            "with PAPER_PRIORITY_DATA_DIR set to the staged data/raw directory."
        )
    if dest.exists() and source.resolve() != dest.resolve():
        raise ValueError(f"An FT cache is already staged at {dest}; omit --ft-cache to use it")
    _check_ft_cache(source, ids, target_fingerprint)
    if source.resolve() != dest.resolve():
        shutil.copyfile(source, dest)


def _check_ft_cache(source: Path, ids: np.ndarray, target_fingerprint: str) -> None:
    with np.load(source) as cache:
        if not np.array_equal(cache["ids"], ids):
            raise ValueError(f"Fine-tune cache IDs do not match this cohort: {source}")
        if "train_target_sha256" not in cache or cache["train_target_sha256"].item() != (
            target_fingerprint
        ):
            raise ValueError(f"Fine-tune cache was not built on this training subset: {source}")
        if "key" not in cache or cache["key"].item() != FT_BLOCK:
            raise ValueError(
                f"Fine-tune cache does not identify the configured block {FT_BLOCK}: {source}"
            )
        pred = cache["pred"]
        if pred.shape[1:] != (len(ids), 4) or cache["fold"].shape != pred.shape[:2]:
            raise ValueError(f"Unexpected fine-tune cache shape: {source}")
        if not np.isfinite(pred).all() or (pred < 0).any() or (pred > 1).any():
            raise ValueError(f"Fine-tune cache contains invalid probabilities: {source}")


def _prepare(out: Path, args: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray, dict]:
    protected = (REPO, Path(DATA_DIR).resolve(), Path(ARTIFACTS_DIR).resolve())
    if any(out.is_relative_to(path) for path in protected):
        raise ValueError("--output must be outside the repository and reference input directories")
    source = (Path(DATA_DIR) / "train.csv").read_bytes()
    papers = pd.read_csv(BytesIO(source)).sort_values("id").reset_index(drop=True)
    train, holdout = _split_papers(papers, args)
    train = _subsample_train(train, args.train_fraction)
    # Rows the pipeline (and a fine-tune cache built on the staged files) sees, sorted by id.
    ids = np.sort(np.concatenate([train["id"].to_numpy(), holdout["id"].to_numpy()]))
    prepared = out / "prepared.json"
    provenance = {
        "holdout_ids_sha256": _ids_sha256(holdout["id"].to_numpy()),
        "train_target_sha256": _train_target_sha256(train),
        "source_sha256": _sha256(source),
        "split_seed": args.split_seed,
        "cohort": "early" if args.early_only else "pool",
        "extra_blocks": EXTRA_BLOCKS,
    }
    if args.train_fraction != 1.0:
        provenance.update(train_fraction=args.train_fraction, n_train=len(train))
    if prepared.exists():
        existing = json.loads(prepared.read_text())
        for path, digest in existing.pop("staged_sha256").items():
            if _sha256((out / path).read_bytes()) != digest:
                raise ValueError(f"Staged file was changed: {path}")
        if existing != provenance:
            raise ValueError("Prepared cohort or embedding configuration differs; use a new output")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("--output must be empty or contain a prepared validation cohort")
        _create_stage(out, train, holdout, ids, provenance)
    return holdout, ids, provenance


def _create_stage(
    out: Path, train: pd.DataFrame, holdout: pd.DataFrame, ids: np.ndarray, provenance: dict
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        raw = stage / "data" / "raw"
        _stage_inputs(raw, train, holdout)
        _stage_embeddings(stage / "artifacts", ids)
        holdout_ids = stage / "holdout_ids.csv"
        holdout[["id"]].to_csv(holdout_ids, index=False)
        paths = [holdout_ids, *(raw / name for name in STAGED_FILES)]
        paths += sorted((stage / "artifacts").rglob("*.npz"))
        staged_sha256 = {str(path.relative_to(stage)): _sha256(path.read_bytes()) for path in paths}
        for path in stage.iterdir():
            path.rename(out / path.name)
        (out / "prepared.json").write_text(
            json.dumps(dict(provenance, staged_sha256=staged_sha256), indent=2) + "\n"
        )


def _predict(out: Path) -> tuple[float, float]:
    artifacts = out / "artifacts"
    submission = artifacts / "submission.csv"
    if submission.exists() or (out / "holdout_metrics.json").exists():
        raise ValueError(f"Validation results already exist under {out}; use a new output")
    env = dict(
        os.environ,
        PAPER_PRIORITY_DATA_DIR=str(out / "data" / "raw"),
        PAPER_PRIORITY_ARTIFACTS_DIR=str(artifacts),
        PAPER_PRIORITY_REPORTS_DIR=str(out / "reports"),
        PAPER_PRIORITY_LOG_LEVEL="INFO",
        PAPER_PRIORITY_ANALYSIS="false",
        PAPER_PRIORITY_COMPARE_ONLY="false",
        PYTHONHASHSEED="0",
        MPLBACKEND="Agg",
    )
    log = out / "pipeline.log"
    # A previous attempt failed: keep its log for diagnosis instead of overwriting it.
    if log.exists():
        attempt = 1
        while (out / f"pipeline.failed-{attempt}.log").exists():
            attempt += 1
        log.rename(out / f"pipeline.failed-{attempt}.log")
    with log.open("w") as stream:
        res = subprocess.run(
            [sys.executable, "-m", "paper_priority.app.main"],
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if res.returncode != 0:
        raise RuntimeError(f"Pipeline failed (exit {res.returncode}); see {log}")
    match = CUTOFF.search(log.read_text())
    if match is None:
        raise RuntimeError(f"Could not read the calibrated cutoff; see {log}")
    beta, keep = map(float, match.groups())
    return beta, keep if KEEP_OVERRIDE is None else KEEP_OVERRIDE


def _paired_splits(
    y: np.ndarray, priority: np.ndarray, ids: np.ndarray, args: argparse.Namespace
) -> pd.DataFrame:
    rng = np.random.default_rng(args.split_seed)
    rows = []
    for i in range(args.n_samples):
        take = np.sort(rng.choice(len(ids), args.sample_size, replace=False))
        score, q, r = compute_competition_metric(y[take], priority[take], ids[take])
        rows.append((i, _ids_sha256(ids[take]), score, q, r))
    return pd.DataFrame(rows, columns=["sample", "sample_ids_sha256", "score", "q", "r"])


def _score(
    out: Path, holdout: pd.DataFrame, cutoff: tuple[float, float], args: argparse.Namespace
) -> dict:
    pred = pd.read_csv(out / "artifacts" / "submission.csv")
    ids = holdout["id"].to_numpy()
    if not np.array_equal(pred["id"].to_numpy(), ids):
        raise ValueError("Submission IDs do not match holdout IDs")
    priority, y = pred["priority"].to_numpy(), holdout["Label"].to_numpy()
    result = dict(
        zip(("score", "q", "r"), compute_competition_metric(y, priority, ids), strict=True)
    )
    paired = _paired_splits(y, priority, ids, args)
    pred.to_csv(out / "holdout_predictions.csv", index=False)
    paired.to_csv(out / "paired_splits.csv", index=False)
    return dict(
        result,
        beta=cutoff[0],
        keep=cutoff[1],
        auc_priority=float(roc_auc_score(y > 1, priority)),
        kept=int((priority > 0).sum()),
        n_holdout=len(ids),
        sample_size=args.sample_size,
        n_samples=args.n_samples,
        sample_mean=float(paired["score"].mean()),
        sample_std=float(paired["score"].std(ddof=0)),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--holdout-size", type=int, default=596)
    cohorts = ap.add_mutually_exclusive_group()
    cohorts.add_argument("--holdout-ids", type=Path)
    cohorts.add_argument(
        "--early-only", action="store_true", help="hold out every paper with id < 713"
    )
    ap.add_argument("--sample-size", type=int, default=298)
    ap.add_argument("--n-samples", type=int, default=200)
    ap.add_argument(
        "--train-fraction",
        type=float,
        default=1.0,
        help="keep this share of the training rows (stratified, seed 0) for a learning curve",
    )
    ap.add_argument("--ft-cache", type=Path)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if args.n_samples < 1 or args.sample_size < 1:
        ap.error("--n-samples and --sample-size must be positive")
    if not 0 < args.train_fraction <= 1:
        ap.error("--train-fraction must be in (0, 1]")
    out = args.output.resolve()
    try:
        holdout, ids, provenance = _prepare(out, args)
        if args.prepare_only:
            print(f"Prepared holdout ({len(holdout)} papers) in {out}")
            return
        if args.sample_size > len(holdout):
            raise ValueError("--sample-size exceeds holdout size")
        if (holdout["Label"] > 1).nunique() != 2:
            raise ValueError("Holdout requires both worthwhile and non-worthwhile labels")
        _stage_ft_cache(out / "artifacts", args.ft_cache, ids, provenance["train_target_sha256"])
        cutoff = _predict(out)
        result = _score(out, holdout, cutoff, args)
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        ap.error(str(exc))
    metrics = dict(provenance, **result, seed=SEED, ft_block=FT_BLOCK, tune_extra=TUNE_EXTRA_BLOCKS)
    (out / "holdout_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
