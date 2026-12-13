"""Gộp dự đoán của 27 mô hình Package V2 (scripts/package_v2/) thành cache cho PAPER_PRIORITY_PARTNER_BLEND.

  uv run python scripts/build_partner_cache.py --key pkg_v2

Đọc <artifacts>/package_v2/preds_*.npz và rows.npz (id, fold, cờ kỷ yếu) do môi trường train ghi; thiếu một mô
hình là lỗi. Cache không chứa nhãn. Ghi <artifacts>/<key>_preds.npz, không ghi đè cache đã có: dựng lại để so
thì đặt PAPER_PRIORITY_ARTIFACTS_DIR từ lúc train hoặc dùng --key khác.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from paper_priority.shared.config import ARTIFACTS_DIR

# thứ tự cột của artifacts/pkg_v2_preds.npz
MODELS = [
    "title_tfidf_ord", "title_tfidf_ridge", "enriched_tfidf_ord", "enriched_tfidf_ridge",
    "lgb_title", "catboost_title", "xgb_title", "emblin_concat", "mlp",
    "lgb_hybrid", "catboost_hybrid", "xgb_hybrid", "catboost_raw", "xgb_raw",
    "lgb_bagged", "catboost_bagged", "xgb_bagged",
    "ft_specter2_full", "ft_specter2_title", "ft_specter2_context", "ft_scibert_title", "ft_scibert_full",
    "ft_bge_large_title", "ft_bge_large_context", "ft_e5_large_title", "ft_e5_large_context", "ft_uae_large_title",
]  # fmt: skip
PARTS = {"oof_g": "oof_g", "oof_u": "oof_u", "test_g": "te_g", "test_u": "te_u"}


def build(key: str, artifacts: Path) -> Path:
    out, work = artifacts / f"{key}_preds.npz", artifacts / "package_v2"
    if out.exists():
        raise SystemExit(f"{out} exists; caches are references and are not rebuilt in place")
    rows_path, paths = work / "rows.npz", [work / f"preds_{name}.npz" for name in MODELS]
    missing = [p.name for p in (rows_path, *paths) if not p.exists()]
    if missing:
        raise SystemExit(f"missing in {work}: {', '.join(missing)}")
    preds = [np.load(p) for p in paths]
    stacked = {
        field: np.column_stack([np.clip(p[part], 0.0, 1.0) for p in preds]).astype(np.float32)
        for field, part in PARTS.items()
    }
    if not all(np.isfinite(values).all() for values in stacked.values()):
        raise SystemExit("predictions contain NaN or inf")
    digests = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    np.savez_compressed(
        out,
        **np.load(rows_path),
        models=np.array(MODELS),
        member_sha256=np.array(json.dumps(digests)),
        **stacked,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--key", default="pkg_v2")
    out = build(ap.parse_args().key, Path(ARTIFACTS_DIR))
    print(f"{out}: {out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
