"""Nguồn embedding bổ sung cho khối Level-1 + k-NN riêng (bật bằng PAPER_PRIORITY_EXTRA_BLOCKS).

- Encoder tiêu đề lớn (forward NumPy trên snapshot HF, cache float16 artifacts/title_emb_<khoá>.npz).
- Embedding dựng sẵn từ dữ liệu ngoài theo DOI (scripts/build_external_embeddings.py):
  bài không có dữ liệu ngoài được điền vector trung bình của các bài có (k-NN ~ prior).
- Embedding tiêu đề dựng sẵn ngoài pipeline bằng mô hình cần torch (scripts/build_st_title_embeddings.py,
  môi trường uv tạm): pipeline chỉ đọc cache, không tính lại.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from paper_priority.shared.config import ARTIFACTS_DIR, HF_HUB_DIR
from paper_priority.shared.logger import get_logger

from .embeddings import _save_new_embedding_cache, encode_bert_safetensors, resolve_snapshot

log = get_logger(__name__)

# khoá -> (thư mục snapshot trong HF hub, pooling, tiền tố văn bản, có thêm "VENUE: " hay không)
EXTRA_TITLE_ENCODERS: dict[str, tuple[str, str, str, bool]] = {
    "e5_large_t": ("models--intfloat--e5-large-v2", "mean", "query: ", False),  # ứng viên §5.2
    "e5_large_vt": ("models--intfloat--e5-large-v2", "mean", "query: ", True),
    "bge_large_t": ("models--BAAI--bge-large-en-v1.5", "cls", "", False),
    "bge_large_vt": ("models--BAAI--bge-large-en-v1.5", "cls", "", True),
    "gte_large_vt": ("models--thenlper--gte-large", "mean", "", True),
    "bge_small_t": ("models--BAAI--bge-small-en-v1.5", "cls", "", False),
}
# khoá -> file npz (ids, emb) trong artifacts/, dựng bằng scripts/build_st_title_embeddings.py
PRECOMPUTED_TITLE_EMBEDDINGS: dict[str, str] = {
    "qwen3e_06b_t": "title_emb_qwen3e_06b_t.npz",  # Qwen/Qwen3-Embedding-0.6B, instruction chủ đề
    "qwen3e_4b_t": "title_emb_qwen3e_4b_t.npz",  # Qwen/Qwen3-Embedding-4B, như trên, float16
}
# khoá -> file npz (ids, emb, has) trong artifacts/
EXTERNAL_EMBEDDINGS: dict[str, str] = {
    "s2_specter2": "external/s2_specter2.npz",
    "abstract_bge_small": "external/abstract_bge_small.npz",
    "tldr_bge_small": "external/tldr_bge_small.npz",
}


def encode_texts(
    texts: list[str], repo_dir: str, pool: str, max_len: int = 64
) -> np.ndarray | None:
    """Encode văn bản bằng snapshot `refs/main` của `repo_dir` trong HF hub (None nếu chưa có)."""
    snap = resolve_snapshot(HF_HUB_DIR, repo_dir)
    if snap is None:
        return None
    return encode_bert_safetensors(texts, snap, max_len=max_len, batch_size=128, pool=pool)


def load_or_compute_extra_title_embeddings(full: pd.DataFrame, key: str) -> np.ndarray:
    """Embedding tiêu đề của encoder bổ sung `key`; cache float16 ở artifacts/title_emb_<key>.npz."""
    repo_dir, pool, prefix, with_venue = EXTRA_TITLE_ENCODERS[key]
    cache_path = Path(ARTIFACTS_DIR) / f"title_emb_{key}.npz"
    cache_exists = cache_path.exists()
    if cache_exists:
        with np.load(cache_path) as cache:
            if np.array_equal(cache["ids"], full["id"].values):
                return cache["emb"].astype(np.float32)
        log.warning(
            "Embedding cache %s does not match the current ids; recomputing without changing it.",
            cache_path,
        )
    venue = full["venue"].str.upper() + ": " if with_venue else ""
    emb = encode_texts((prefix + venue + full["clean_title"]).tolist(), repo_dir, pool)
    if emb is None:
        log.warning(
            "No usable cache %s and no snapshot %s under %s: %s embeddings are set to 0, "
            "so results will DIFFER from the reported submission.",
            cache_path,
            repo_dir,
            HF_HUB_DIR,
            key,
        )
        return np.zeros((len(full), 1), dtype=np.float32)
    emb = emb.astype(np.float16)  # cache gọn; tính mới và đọc cache cho cùng giá trị
    if not cache_exists:
        _save_new_embedding_cache(cache_path, ids=full["id"].values, emb=emb)
    return emb.astype(np.float32)


def _load_external(full: pd.DataFrame, key: str) -> np.ndarray:
    path = Path(ARTIFACTS_DIR) / EXTERNAL_EMBEDDINGS[key]
    cache = np.load(path) if path.exists() else None
    if cache is None or not np.array_equal(cache["ids"], full["id"].values):
        log.warning("External embedding %s missing or misaligned: block %s is set to 0.", path, key)
        return np.zeros((len(full), 1), dtype=np.float32)
    emb = cache["emb"].astype(np.float32)
    has = cache["has"].astype(bool)
    if not has.any():
        log.warning("External embedding %s has no rows with data: block %s is set to 0.", path, key)
        return np.zeros((len(full), 1), dtype=np.float32)
    emb[~has] = emb[has].mean(axis=0)
    return emb


def _load_precomputed(full: pd.DataFrame, key: str) -> np.ndarray:
    path = Path(ARTIFACTS_DIR) / PRECOMPUTED_TITLE_EMBEDDINGS[key]
    cache = np.load(path) if path.exists() else None
    if cache is None or not np.array_equal(cache["ids"], full["id"].values):
        log.warning(
            "Precomputed embedding %s missing or misaligned (scripts/build_st_title_embeddings.py "
            "builds it): block %s is set to 0.",
            path,
            key,
        )
        return np.zeros((len(full), 1), dtype=np.float32)
    return cache["emb"].astype(np.float32)


def load_extra_embeddings(full: pd.DataFrame, key: str) -> np.ndarray:
    """Ma trận embedding (n_rows, d) của nguồn bổ sung `key` (encoder tiêu đề hoặc dữ liệu ngoài)."""
    if key in EXTRA_TITLE_ENCODERS:
        return load_or_compute_extra_title_embeddings(full, key)
    if key in PRECOMPUTED_TITLE_EMBEDDINGS:
        return _load_precomputed(full, key)
    if key in EXTERNAL_EMBEDDINGS:
        return _load_external(full, key)
    raise KeyError(f"Unknown extra embedding block {key!r}")
