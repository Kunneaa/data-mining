"""Dựng cache dẫn xuất (được commit) từ artifacts/external/*.jsonl của fetch_external_metadata.py.

Chạy từ gốc repo:  uv run python scripts/build_external_embeddings.py --output-dir <thư mục mới>
Mặc định ghi vào artifacts/external/ nếu chưa có cache (không chứa văn bản abstract/TLDR):
  s2_specter2.npz         ids, emb (float16, 768-d SPECTER2 của Semantic Scholar), has
  abstract_bge_small.npz  ids, emb (float16, bge-small CLS trên "title. abstract", không có abstract
                          thì chỉ title), has (toàn True), has_abstract
  tldr_bge_small.npz      như trên với TLDR của Semantic Scholar ("title. tldr"), has_tldr
  external_metadata.csv   id, nguồn khớp, cờ có abstract/TLDR/SPECTER2, fields-of-study, topics OpenAlex
Bản ghi chỉ được dùng khi tiêu đề trả về khớp tiêu đề gốc (ratio >= 0.85, hoặc tiêu đề này là tiền tố
của tiêu đề kia và bản ngắn >= 5 từ) — DOI dùng chung giữa các bài khác nhau bị loại theo cách này.
"""

from __future__ import annotations

import argparse
import json
import re
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from paper_priority.modules.featurize import encode_texts
from paper_priority.modules.preprocessing import load_and_clean_data
from paper_priority.shared.config import ARTIFACTS_DIR, DATA_DIR

EXT = Path(ARTIFACTS_DIR) / "external"
OUTPUTS = (
    "s2_specter2.npz",
    "abstract_bge_small.npz",
    "tldr_bge_small.npz",
    "external_metadata.csv",
)


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def title_ok(rec: dict | None, title: str) -> bool:
    if not rec or not rec.get("found"):
        return False
    if rec.get("title_sim", 0.0) >= 0.85:
        return True
    short, long_ = sorted((_norm(title), _norm(rec.get("title") or "")), key=len)
    return len(short.split()) >= 5 and long_.startswith(short)


def clean_abstract(text: str | None) -> str | None:
    if not text:
        return None
    out = re.sub(r"\s+", " ", text).strip()
    out = re.sub(r"^(abstract|summary)[\s.:—-]+", "", out, flags=re.IGNORECASE)
    return out if len(out) >= 40 else None


def load_jsonl(name: str) -> dict[int, dict]:
    path = EXT / name
    if not path.exists():
        return {}
    return {rec["id"]: rec for rec in map(json.loads, path.read_text().splitlines())}


def gather(full: pd.DataFrame) -> pd.DataFrame:
    s2, oa, cr = (
        load_jsonl("s2_papers.jsonl"),
        load_jsonl("openalex.jsonl"),
        load_jsonl("crossref.jsonl"),
    )
    rows = []
    for pid, title in zip(full["id"].astype(int), full["clean_title"], strict=True):
        srcs = {"s2": s2.get(pid), "openalex": oa.get(pid), "crossref": cr.get(pid)}
        good = {k: r for k, r in srcs.items() if title_ok(r, title)}
        abs_src = next((k for k, r in good.items() if clean_abstract(r.get("abstract"))), None)
        s2r = good.get("s2") or {}
        rows.append(
            {
                "id": pid,
                "s2_match": "s2" in good,
                "openalex_match": "openalex" in good,
                "abstract_source": abs_src or "",
                "abstract": clean_abstract(good[abs_src]["abstract"]) if abs_src else None,
                "tldr": s2r.get("tldr") or None,
                "has_tldr": bool(s2r.get("tldr")),
                "specter_v2": s2r.get("specter_v2"),
                "fields_of_study": ";".join(
                    sorted(
                        set((s2r.get("fieldsOfStudy") or []) + (s2r.get("s2FieldsOfStudy") or []))
                    )
                ),
                "openalex_topics": ";".join((good.get("openalex") or {}).get("topics") or []),
            }
        )
    return pd.DataFrame(rows)


def encode_title_plus(full: pd.DataFrame, extra: pd.Series, out: Path, flag: str) -> np.ndarray:
    """bge-small (CLS) trên "title. <extra>" (chỉ title khi thiếu), ghi cache vào `out`."""
    texts = [
        t + (". " + x if isinstance(x, str) else "")
        for t, x in zip(full["clean_title"], extra, strict=True)
    ]
    emb = encode_texts(texts, "models--BAAI--bge-small-en-v1.5", "cls", max_len=256)
    if emb is None:
        raise SystemExit("bge-small-en-v1.5 snapshot not found under the HF hub directory")
    has_x = np.array([isinstance(x, str) for x in extra])
    np.savez_compressed(
        out,
        ids=full["id"].values,
        emb=emb.astype(np.float16),
        has=np.ones(len(full), dtype=bool),
        **{flag: has_x},
    )
    return has_x


def write_caches(full: pd.DataFrame, meta: pd.DataFrame, out: Path) -> pd.DataFrame:
    ids = meta["id"].values
    has_spec = meta["specter_v2"].notna().values
    spec = np.zeros((len(meta), 768), dtype=np.float32)
    if has_spec.any():
        spec[has_spec] = np.array(meta.loc[has_spec, "specter_v2"].tolist(), dtype=np.float32)
    np.savez_compressed(out / "s2_specter2.npz", ids=ids, emb=spec.astype(np.float16), has=has_spec)

    has_abs = encode_title_plus(
        full, meta["abstract"], out / "abstract_bge_small.npz", "has_abstract"
    )
    encode_title_plus(full, meta["tldr"], out / "tldr_bge_small.npz", "has_tldr")

    summary = meta.drop(columns=["abstract", "specter_v2", "tldr"]).assign(
        has_abstract=has_abs, has_specter2=has_spec
    )
    summary.to_csv(out / "external_metadata.csv", index=False)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output-dir", type=Path, default=EXT, help="directory for new cache files")
    out = ap.parse_args().output_dir
    for name in OUTPUTS:
        path = out / name
        if path.exists() or path.is_symlink():
            ap.error(f"{path} already exists; pass a new --output-dir")

    data = Path(DATA_DIR)
    full, _ = load_and_clean_data(
        str(data / "train.csv"), str(data / "Test.csv"), str(data / "Submission.csv")
    )
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temporary, ExitStack() as rollback:
        staged = Path(temporary)
        summary = write_caches(full, gather(full), staged)
        for name in OUTPUTS:
            path = out / name
            path.hardlink_to(staged / name)
            rollback.callback(path.unlink)
        rollback.pop_all()

    tr = full["is_test"].values == 0
    for col in ("s2_match", "has_abstract", "has_tldr", "has_specter2"):
        v = summary[col].values.astype(bool)
        print(f"{col:14s} all {v.mean():.3f}  train {v[tr].mean():.3f}  test {v[~tr].mean():.3f}")


if __name__ == "__main__":
    main()
