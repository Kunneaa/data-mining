"""Sàng lọc ADR-0009 theo fold các lần chạy PAPER_PRIORITY_ANALYSIS=1 (REPORT §5.2).

Ghép theo seed 42/43/44 và kiểm dấu vân tay của 15 fold cho mỗi cặp. Ở mỗi seed cần ΔAUC >= 0.010
hoặc ΔPriv-298 >= 0.005, đồng thời p < 0.05 / N. P hai phía luôn tính trên hiệu AUC theo từng fold
(Nadeau & Bengio, 2003), kể cả khi tiêu chí hiệu ứng đạt nhờ ΔPriv-298. N gồm cả ứng viên hiện tại.
`--p-on score` (ADR-0010) lấy p từ hiệu điểm cuộc thi theo fold thay cho hiệu AUC, dành cho ứng viên
không đổi g, w (hiệu AUC khi đó bằng 0 theo cấu trúc); mặc định `auc`.
`--descriptive` đọc cả bảng lưu cũ và chỉ in so sánh, không kết luận theo quy tắc nhận.
Kiểm tra này dùng OOF hiện hành. Kiểm thử toàn pipeline trên phần giữ riêng là một bước riêng.

Chạy từ gốc repo:
  uv run python scripts/compare_runs.py --tested 39 \
    --base RUN_f_s42 RUN_f_s43 RUN_f_s44 --cand RUN_x_s42 RUN_x_s43 RUN_x_s44
"""

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import pandas as pd

from paper_priority.modules.evaluation import corrected_resampled_ttest

N_TRAIN, N_TEST = 1995, 499  # hàng train / đánh giá của một fold (5-fold trên 2 494 bài train)
MIN_DAUC, MIN_DSIM, ALPHA = 0.010, 0.005, 0.05
ADR_SEEDS = (42, 43, 44)
FOLD_KEYS = {(r, f) for r in range(3) for f in range(5)}
FINGERPRINT_KEYS = {f"{r}:{f}" for r, f in FOLD_KEYS}


@dataclass(frozen=True)
class AnalysisRun:
    path: Path
    seed: int
    auc: float
    sim298: float
    nested: float
    folds: pd.DataFrame
    fingerprints: dict[str, str] | None


def _run(path: Path) -> AnalysisRun:
    tables = path / "tables"
    groups = pd.read_csv(tables / "ablation_groups.csv")
    folds = pd.read_csv(tables / "ablation_folds.csv")
    meta = json.loads((tables / "analysis_meta.json").read_text())
    full = groups.loc[groups["group"] == "none"]
    if len(full) != 1:
        raise ValueError(f"{path}: cần đúng một dòng group=none trong ablation_groups.csv")
    folds = folds.loc[folds["group"] == "none"].set_index(["repeat", "fold"])
    if not folds.index.is_unique:
        raise ValueError(f"{path}: có fold trùng trong ablation_folds.csv")
    seed = meta["seed"]
    if not isinstance(seed, int):
        raise ValueError(f"{path}: seed trong analysis_meta.json phải là số nguyên")
    auc = float(full.iloc[0]["auc"])
    sim298 = float(full.iloc[0]["sim298"])
    nested = float(meta["nested_procedure"][0])
    if not all(isfinite(metric) for metric in (auc, sim298, nested)):
        raise ValueError(f"{path}: AUC, Priv-298 và nested phải là các số hữu hạn")
    return AnalysisRun(path, seed, auc, sim298, nested, folds, meta.get("fold_fingerprints"))


def _validate_folds(run: AnalysisRun) -> None:
    if set(run.folds.index) != FOLD_KEYS or not (
        run.folds["auc"].between(0, 1).all() and run.folds["score"].between(0, 1).all()
    ):
        raise ValueError(f"{run.path}: cần đủ đúng 15 fold với AUC và điểm hợp lệ")
    fingerprints = run.fingerprints
    if (
        not isinstance(fingerprints, dict)
        or set(fingerprints) != FINGERPRINT_KEYS
        or not all(
            isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in fingerprints.values()
        )
    ):
        raise ValueError(
            f"{run.path}: thiếu dấu vân tay SHA-256 của 15 fold, "
            "tạo lại phân tích hoặc dùng --descriptive cho bảng cũ"
        )


def _by_seed(paths: Sequence[Path], side: str) -> dict[int, AnalysisRun]:
    runs = [_run(path) for path in paths]
    if sorted(run.seed for run in runs) != list(ADR_SEEDS):
        raise ValueError(f"{side}: cần đúng một lần chạy cho mỗi seed 42/43/44")
    for run in runs:
        _validate_folds(run)
    return {run.seed: run for run in runs}


def _compare(base: AnalysisRun, cand: AnalysisRun, *, descriptive: bool, p_on: str) -> dict:
    if base.seed != cand.seed:
        raise ValueError(f"{base.path} và {cand.path}: seed không khớp")
    if not descriptive and base.fingerprints != cand.fingerprints:
        raise ValueError(
            f"seed {base.seed}: dấu vân tay fold không khớp giữa {base.path} và {cand.path}"
        )
    diff = (cand.folds[p_on] - base.folds[p_on]).dropna().to_numpy()
    return {
        "seed": cand.seed,
        "cand": cand.path.name,
        "auc": cand.auc,
        "dauc": round(cand.auc - base.auc, 12),
        "sim298": cand.sim298,
        "dsim298": round(cand.sim298 - base.sim298, 12),
        "dnested": cand.nested - base.nested,
        "p_auc": corrected_resampled_ttest(diff, N_TRAIN, N_TEST)[1],  # p trên cột `p_on`
    }


def _compare_runs(
    bases: Sequence[Path], candidates: Sequence[Path], *, descriptive: bool, p_on: str = "auc"
) -> pd.DataFrame:
    if descriptive:
        pairs = [(_run(b), _run(c)) for b, c in zip(bases, candidates, strict=True)]
    else:
        base = _by_seed(bases, "--base")
        cand = _by_seed(candidates, "--cand")
        pairs = [(base[seed], cand[seed]) for seed in ADR_SEEDS]
    return pd.DataFrame([_compare(b, c, descriptive=descriptive, p_on=p_on) for b, c in pairs])


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", nargs="+", type=Path, required=True)
    ap.add_argument("--cand", nargs="+", type=Path, required=True)
    ap.add_argument(
        "--p-on",
        choices=("auc", "score"),
        default="auc",
        help="cột theo fold dùng cho p hiệu chỉnh; `score` chỉ cho ứng viên không đổi g, w (ADR-0010)",
    )
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--tested", type=int, help="số cấu hình đã đo trên pool, gồm ứng viên")
    modes.add_argument("--descriptive", action="store_true", help="chỉ so sánh, kể cả bảng cũ")
    args = ap.parse_args(argv)
    if len(args.base) != len(args.cand):
        ap.error("--base và --cand phải cùng số thư mục")
    if args.tested is not None and args.tested < 1:
        ap.error("--tested phải là số nguyên dương")
    try:
        df = _compare_runs(args.base, args.cand, descriptive=args.descriptive, p_on=args.p_on)
    except (OSError, KeyError, IndexError, TypeError, ValueError) as exc:
        ap.error(str(exc))

    print(df.round(4).to_string(index=False))
    print(f"TB: ΔAUC {df.dauc.mean():+.4f}  ΔPriv-298 {df.dsim298.mean():+.4f}")
    if args.descriptive:
        print("So sánh mô tả. Chế độ này không xác minh dấu vân tay fold.")
        return 0

    alpha = ALPHA / args.tested
    ok = ((df.dauc >= MIN_DAUC) | (df.dsim298 >= MIN_DSIM)) & (df.p_auc < alpha)
    passed = bool(ok.all())
    print(
        "sàng lọc ADR-0009:",
        "ĐẠT" if passed else "KHÔNG ĐẠT",
        f"({int(ok.sum())}/{len(df)} cặp; p {args.p_on} hai phía < {alpha:.4g})",
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
