"""Cache khối fine-tune = trung bình P(y > k) của vài cache cùng fold (ứng viên N59, F-AVG3).

  PAPER_PRIORITY_SEED=42 uv run python scripts/average_ft_caches.py --members bge_small_ft,bge_base_ft,deberta_v3_base_ft

Đọc artifacts/title_ft_<khoá>_s<seed>.npz của từng thành viên (scripts/build_ft_title_oof.py), kiểm cùng ids,
cùng fold từng hàng và cùng tập huấn luyện (train_target_sha256, khi các cache có), rồi ghi
artifacts/title_ft_<--key>_s<seed>.npz với pred là trung bình cộng, vẫn 4 cột như một khối fine-tune. Không
dùng nhãn; mỗi hàng train vẫn chỉ nhận dự đoán của các mô hình không thấy nhãn của nó. Không ghi đè cache đã có.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from paper_priority.shared.config import ARTIFACTS_DIR, SEED

DEFAULT_KEY = "ft_avg3"


def average(members: list[str], key: str, artifacts: Path, seed: int) -> Path:
    """Ghi cache trung bình của `members` dưới khoá `key`; trả về đường dẫn."""
    out = artifacts / f"title_ft_{key}_s{seed}.npz"
    if out.exists():
        raise SystemExit(f"{out} exists; caches are references and are not rebuilt in place")
    caches = [dict(np.load(artifacts / f"title_ft_{m}_s{seed}.npz")) for m in members]
    first = caches[0]
    for name, cache in zip(members[1:], caches[1:], strict=True):
        if not np.array_equal(cache["ids"], first["ids"]):
            raise SystemExit(f"{name}: ids differ from {members[0]}")
        if not np.array_equal(cache["fold"], first["fold"]):
            raise SystemExit(f"{name}: folds differ from {members[0]}: averaging would leak labels")
    has_target = ["train_target_sha256" in c for c in caches]
    targets = {c["train_target_sha256"].item() for c in caches if "train_target_sha256" in c}
    if (any(has_target) and not all(has_target)) or len(targets) > 1:
        raise SystemExit("members were built on different training subsets")
    pred = np.mean([c["pred"].astype(np.float64) for c in caches], axis=0).astype(np.float32)
    meta = {
        "members": members,
        "member_sha256": [
            hashlib.sha256((artifacts / f"title_ft_{m}_s{seed}.npz").read_bytes()).hexdigest()
            for m in members
        ],
        "member_params": [
            json.loads(c["params"].item()) if "params" in c else None for c in caches
        ],
    }
    fields = {
        "ids": first["ids"],
        "pred": pred,
        "fold": first["fold"],
        "key": np.array(key),
        "model": np.array("mean:" + ",".join(str(c["model"].item()) for c in caches)),
        "revision": np.array(",".join(str(c["revision"].item()) for c in caches)),
        "params": np.array(json.dumps(meta)),
    }
    if targets:
        fields["train_target_sha256"] = np.array(targets.pop())
    np.savez_compressed(out, **fields)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--members", required=True, help="khoá cache, cách nhau bởi dấu phẩy")
    ap.add_argument("--key", default=DEFAULT_KEY)
    args = ap.parse_args()
    members = [m for m in args.members.split(",") if m]
    if len(members) < 2:
        ap.error("--members needs at least two caches")
    out = average(members, args.key, Path(ARTIFACTS_DIR), SEED)
    print(f"{out}: mean of {', '.join(members)}")


if __name__ == "__main__":
    main()
