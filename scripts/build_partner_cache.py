"""Gộp dự đoán của 27 mô hình Package V2 thành một cache cho PAPER_PRIORITY_PARTNER_BLEND.

  uv run python scripts/build_partner_cache.py --source <bản checkout nhánh teammate-package đã train> --key pkg_v2

Đọc <source>/outputs/preds_*.npz theo đúng danh sách và thứ tự CANDIDATE_MODELS_V2 của src/ensemble_v2.py;
id, fold và cờ tập kỷ yếu lấy từ outputs/rows.npz
do môi trường train ghi (src/export_rows.py), không tính lại ở đây. Thiếu một mô hình là lỗi. Cache không chứa
nhãn. Ghi artifacts/<key>_preds.npz, không ghi đè cache đã có.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np

from paper_priority.shared.config import ARTIFACTS_DIR

PARTS = {"oof_g": "oof_g", "oof_u": "oof_u", "test_g": "te_g", "test_u": "te_u"}


def candidate_files(source: Path) -> list[tuple[str, str]]:
    """CANDIDATE_MODELS_V2 đọc bằng ast, không chạy file nguồn."""
    tree = ast.parse((source / "src" / "ensemble_v2.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "CANDIDATE_MODELS_V2":
            return ast.literal_eval(node.value)
    raise SystemExit("CANDIDATE_MODELS_V2 not found in src/ensemble_v2.py")


def build(source: Path, key: str, artifacts: Path) -> Path:
    out = artifacts / f"{key}_preds.npz"
    if out.exists():
        raise SystemExit(f"{out} exists; caches are references and are not rebuilt in place")
    models = candidate_files(source)
    paths = [source / "outputs" / name for _, name in models]
    rows_path = source / "outputs" / "rows.npz"
    missing = [p.name for p in (rows_path, *paths) if not p.exists()]
    if missing:
        raise SystemExit(f"missing predictions: {', '.join(missing)}")
    rows = dict(np.load(rows_path))
    preds = [np.load(p) for p in paths]
    stacked = {
        field: np.column_stack([np.clip(p[part], 0.0, 1.0) for p in preds]).astype(np.float32)
        for field, part in PARTS.items()
    }
    if not all(np.isfinite(values).all() for values in stacked.values()):
        raise SystemExit("predictions contain NaN or inf")
    np.savez_compressed(
        out,
        **rows,
        models=np.array([name for name, _ in models]),
        member_sha256=np.array(
            json.dumps([hashlib.sha256(p.read_bytes()).hexdigest() for p in paths])
        ),
        **stacked,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--key", default="pkg_v2")
    args = ap.parse_args()
    out = build(args.source.resolve(), args.key, Path(ARTIFACTS_DIR))
    print(f"{out}: {out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
