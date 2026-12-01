"""Compare preselected Private sets on the same paired outer holdout samples.

Provide each --run as NAME=DIR from outer_validation.py. For example:
  uv run python scripts/compare_holdout_sets.py --baseline f --current f,wide,external \
      --run f=HOLDOUT_F --run wide=HOLDOUT_F064 --run external=HOLDOUT_E5EXT
"""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from paper_priority.modules.evaluation import compute_competition_metric
from paper_priority.shared.config import DATA_DIR

PROVENANCE = ("cohort", "split_seed", "source_sha256", "train_target_sha256", "holdout_ids_sha256")
SAMPLING = ("seed", "n_holdout", "n_samples", "sample_size")
CONFIG = ("extra_blocks", "ft_block", "tune_extra", "beta", "keep", "kept")


def _read_source(path: Path) -> tuple[str, pd.Series]:
    content = path.read_bytes()
    data = pd.read_csv(BytesIO(content), usecols=["id", "Label"], dtype="int64")
    labels = data.set_index("id")["Label"]
    if not labels.index.is_unique or not labels.between(1, 5).all():
        raise ValueError(f"{path}: expected unique training IDs and labels from 1 to 5")
    return hashlib.sha256(content).hexdigest(), labels


def _read_run(folder: Path, source_hash: str, labels: pd.Series) -> tuple[dict, np.ndarray]:
    prepared = json.loads((folder / "prepared.json").read_text())
    metrics = json.loads((folder / "holdout_metrics.json").read_text())
    if any(prepared[key] != metrics[key] for key in (*PROVENANCE, "extra_blocks")):
        raise ValueError(f"{folder}: preparation and scoring metadata differ")
    if metrics["source_sha256"] != source_hash:
        raise ValueError(f"{folder}: original training CSV does not match the holdout source hash")
    ids_path = folder / "holdout_ids.csv"
    if (
        hashlib.sha256(ids_path.read_bytes()).hexdigest()
        != prepared["staged_sha256"][ids_path.name]
    ):
        raise ValueError(f"{folder}: staged holdout ID file changed")
    ids = pd.read_csv(ids_path, dtype={"id": "int64"})["id"].to_numpy(dtype="<i8")
    if (
        len(ids) != metrics["n_holdout"]
        or len(ids) != len(np.unique(ids))
        or hashlib.sha256(ids.tobytes()).hexdigest() != metrics["holdout_ids_sha256"]
    ):
        raise ValueError(f"{folder}: holdout IDs do not match the manifest")
    if not pd.Index(ids).isin(labels.index).all():
        raise ValueError(f"{folder}: holdout IDs are missing from the original training CSV")
    y = labels.loc[ids].to_numpy(dtype=np.int64)
    pred = pd.read_csv(
        folder / "holdout_predictions.csv", dtype={"id": "int64"}, float_precision="round_trip"
    )
    priority = pred["priority"].to_numpy(dtype=float)
    if (
        not np.array_equal(pred["id"], ids)
        or not np.isfinite(priority).all()
        or (priority < 0).any()
        or np.count_nonzero(priority) != metrics["kept"]
    ):
        raise ValueError(f"{folder}: predictions do not match the scored holdout")
    return metrics, _read_samples(folder, ids, y, priority, metrics)


def _read_samples(
    folder: Path, ids: np.ndarray, y: np.ndarray, priority: np.ndarray, metrics: dict
) -> np.ndarray:
    n, size = metrics["n_samples"], metrics["sample_size"]
    if n < 1 or not 1 <= size <= len(ids):
        raise ValueError(f"{folder}: invalid sampling dimensions")
    samples = pd.read_csv(folder / "paired_splits.csv", float_precision="round_trip").sort_values(
        "sample"
    )
    rng = np.random.default_rng(metrics["split_seed"])
    draws = [np.sort(rng.choice(len(ids), size, replace=False)) for _ in range(n)]
    hashes = [hashlib.sha256(ids[take].tobytes()).hexdigest() for take in draws]
    if not np.array_equal(samples["sample"], np.arange(n)) or hashes != list(
        samples["sample_ids_sha256"]
    ):
        raise ValueError(f"{folder}: sample IDs do not match the declared draws")

    saved = samples[["score", "q", "r"]].to_numpy(dtype=float)
    checked = np.array(
        [compute_competition_metric(y[take], priority[take], ids[take]) for take in draws]
    )
    scores = checked[:, 0]
    if (
        (saved < 0).any()
        or (saved > 1).any()
        or not np.allclose(saved, checked, rtol=0, atol=1e-12)
        or not np.allclose(
            [scores.mean(), scores.std()],
            [metrics["sample_mean"], metrics["sample_std"]],
            rtol=0,
            atol=1e-12,
        )
    ):
        raise ValueError(f"{folder}: paired scores do not match the recomputed draws or summary")
    return scores


def _paired_difference(scores: np.ndarray, reference: np.ndarray) -> dict:
    delta = scores - reference
    return {
        "mean": float(delta.mean()),
        "std": float(delta.std()),
        "better": int(np.count_nonzero(delta > 0)),
        "equal": int(np.count_nonzero(delta == 0)),
        "worse": int(np.count_nonzero(delta < 0)),
    }


def _describe_set(names: list[str], scores: dict[str, np.ndarray]) -> tuple[dict, np.ndarray]:
    matrix = np.stack([scores[name] for name in names])
    best = matrix.max(axis=0)
    winners = matrix == best
    tied = winners.sum(axis=0) > 1
    return {
        "members": names,
        "mean_best": float(best.mean()),
        "p05_best": float(np.quantile(best, 0.05)),
        "p95_best": float(np.quantile(best, 0.95)),
        "sole_wins": dict(zip(names, (winners & ~tied).sum(axis=1).tolist(), strict=True)),
        "tied_samples": int(np.count_nonzero(tied)),
    }, best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="NAME=DIR")
    ap.add_argument(
        "--source-train",
        type=Path,
        default=Path(DATA_DIR).expanduser() / "train.csv",
        help="Original labeled train.csv used for the holdout, defaults to the configured data dir",
    )
    ap.add_argument("--baseline", required=True, help="Name of the single-file baseline")
    ap.add_argument("--current", required=True, help="Comma-separated names of the current set")
    ap.add_argument("--replacement", help="Comma-separated names of a preregistered alternative")
    args = ap.parse_args()
    try:
        source_hash, labels = _read_source(args.source_train.expanduser())
        scores = {}
        configs = {}
        common = None
        for spec in args.run:
            name, folder = spec.split("=", 1)
            if not name or not folder or name in scores:
                raise ValueError(f"Invalid or duplicate run: {spec}")
            metrics, scores[name] = _read_run(Path(folder), source_hash, labels)
            configs[name] = {key: metrics[key] for key in CONFIG}
            provenance = {key: metrics[key] for key in (*PROVENANCE, *SAMPLING)}
            if common is not None and provenance != common:
                raise ValueError(f"{folder}: runs do not share a holdout and sampling protocol")
            common = provenance
        current = args.current.split(",")
        replacement = args.replacement.split(",") if args.replacement else None
        for names in [current] if replacement is None else [current, replacement]:
            if not 1 <= len(names) <= 3 or len(set(names)) != len(names):
                raise ValueError("Each set must have one to three distinct run names")
        baseline = scores[args.baseline]
        result, best = _describe_set(current, scores)
        output = {
            "holdout": common,
            "member_means": {name: float(score.mean()) for name, score in scores.items()},
            "member_configs": configs,
            "baseline": args.baseline,
            "current": result | {"vs_baseline": _paired_difference(best, baseline)},
        }
        if replacement is not None:
            result, alternative = _describe_set(replacement, scores)
            output["replacement"] = result | {"vs_current": _paired_difference(alternative, best)}
    except (KeyError, OSError, ValueError) as exc:
        ap.error(str(exc))
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
