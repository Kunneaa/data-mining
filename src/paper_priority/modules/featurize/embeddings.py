"""Embedding tiêu đề từ MiniLM-L6 + BGE-small (forward NumPy thuần trên .safetensors) và cache."""

import json
import struct
import unicodedata
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from scipy.special import erf

from paper_priority.shared.config import ARTIFACTS_DIR, HF_HUB_DIR
from paper_priority.shared.logger import get_logger

log = get_logger(__name__)


def _is_punct(ch: str) -> bool:
    cp = ord(ch)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(ch).startswith("P")


def _basic_tokens(text: str) -> list[str]:
    """BasicTokenizer của BERT uncased: bỏ ký tự điều khiển, hạ chữ, bỏ dấu, tách dấu câu."""
    kept = "".join(
        " " if c in "\t\n\r" or unicodedata.category(c) == "Zs" else c
        for c in str(text)
        if (ord(c) not in (0, 0xFFFD) and not unicodedata.category(c).startswith("C"))
        or c in "\t\n\r"
    )
    out: list[str] = []
    for word in unicodedata.normalize("NFC", kept).split():
        nfd = unicodedata.normalize("NFD", word.lower())
        buf = ""
        for ch in (c for c in nfd if unicodedata.category(c) != "Mn"):
            if _is_punct(ch):
                out.extend([buf, ch] if buf else [ch])
                buf = ""
            else:
                buf += ch
        if buf:
            out.append(buf)
    return out


def _wordpiece(word: str, vocab: dict[str, int], unk: int) -> list[int]:
    """WordPiece tham lam dài nhất trước; từ không tách hết thì cả từ thành [UNK] (như HF)."""
    if len(word) > 100:
        return [unk]
    ids, start = [], 0
    while start < len(word):
        end = len(word)
        while end > start and ("##" if start else "") + word[start:end] not in vocab:
            end -= 1
        if end == start:
            return [unk]
        ids.append(vocab[("##" if start else "") + word[start:end]])
        start = end
    return ids


def _bert_token_ids(text: str, vocab: dict[str, int], max_len: int) -> list[int]:
    unk = vocab.get("[UNK]", 100)
    ids = [i for w in _basic_tokens(text) for i in _wordpiece(w, vocab, unk)]
    return [vocab.get("[CLS]", 101), *ids[: max_len - 2], vocab.get("[SEP]", 102)]


def _load_vocab(snap_dir: Path) -> dict[str, int]:
    with (snap_dir / "vocab.txt").open(encoding="utf-8") as f:
        return {line.rstrip("\r\n"): idx for idx, line in enumerate(f)}


def _load_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Tensor của file .safetensors (F32/F16 → float32), bỏ tiền tố "bert." và "embeddings."."""
    tensors = {}
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        data_start = 8 + hdr_len
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            dt = meta["dtype"]
            np_dt = np.float32 if dt == "F32" else (np.float16 if dt == "F16" else np.int64)
            s0, s1 = meta["data_offsets"]
            f.seek(data_start + s0)
            arr = np.frombuffer(f.read(s1 - s0), dtype=np_dt).reshape(meta["shape"])
            tensors[k.removeprefix("bert.").removeprefix("embeddings.")] = (
                arr.astype(np.float32) if np_dt != np.int64 else arr
            )
    return tensors


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    m = x.mean(axis=-1, keepdims=True)
    v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-12) * w + b


def _bert_layer(
    x: np.ndarray, tensors: dict[str, np.ndarray], pf: str, m_add: np.ndarray, n_heads: int
) -> np.ndarray:
    """Một lớp encoder BERT (self-attention + FFN GELU, post-LN) với tensor tiền tố `pf`."""
    bsz, seq, dim = x.shape
    head_dim = dim // n_heads

    def heads(name: str) -> np.ndarray:
        proj = x @ tensors[pf + f"attention.self.{name}.weight"].T
        proj = proj + tensors[pf + f"attention.self.{name}.bias"]
        return proj.reshape(bsz, seq, n_heads, head_dim).transpose(0, 2, 1, 3)

    q, k, v = heads("query"), heads("key"), heads("value")
    sc = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(float(head_dim)) + m_add
    sc_e = np.exp(sc - sc.max(axis=-1, keepdims=True))
    ctx = (
        ((sc_e / sc_e.sum(axis=-1, keepdims=True)) @ v).transpose(0, 2, 1, 3).reshape(bsz, seq, dim)
    )
    x = _layer_norm(
        x
        + (
            ctx @ tensors[pf + "attention.output.dense.weight"].T
            + tensors[pf + "attention.output.dense.bias"]
        ),
        tensors[pf + "attention.output.LayerNorm.weight"],
        tensors[pf + "attention.output.LayerNorm.bias"],
    )
    h = x @ tensors[pf + "intermediate.dense.weight"].T + tensors[pf + "intermediate.dense.bias"]
    inter = 0.5 * h * (1.0 + erf(h / np.sqrt(2.0)))
    return _layer_norm(
        x + (inter @ tensors[pf + "output.dense.weight"].T + tensors[pf + "output.dense.bias"]),
        tensors[pf + "output.LayerNorm.weight"],
        tensors[pf + "output.LayerNorm.bias"],
    )


def encode_bert_safetensors(
    texts: list[str], snap_dir: str, max_len: int = 32, batch_size: int = 512, pool: str = "mean"
) -> np.ndarray:
    """Forward Transformer bằng NumPy thuần trên checkpoint .safetensors cục bộ; trả embedding chuẩn hoá L2."""
    snap = Path(snap_dir)
    vocab = _load_vocab(snap)
    tensors = _load_safetensors(snap / "model.safetensors")
    w_emb = tensors["word_embeddings.weight"]
    dim = w_emb.shape[1]
    p_emb = tensors["position_embeddings.weight"][:max_len]
    t_emb = tensors["token_type_embeddings.weight"][0]
    n_layers = sum(1 for k in tensors if k.endswith("attention.self.query.weight"))
    cfg_path = snap / "config.json"
    n_heads = json.loads(cfg_path.read_text())["num_attention_heads"] if cfg_path.exists() else 12

    n = len(texts)
    ids_all = np.zeros((n, max_len), dtype=np.int32)
    mask_all = np.zeros((n, max_len), dtype=np.float32)
    for idx_t, txt in enumerate(texts):
        tk = _bert_token_ids(txt, vocab, max_len)
        ids_all[idx_t, : len(tk)] = tk
        mask_all[idx_t, : len(tk)] = 1.0
    # padding động: batch gồm câu dài gần nhau
    order = np.argsort(mask_all.sum(axis=1), kind="stable")

    out_embs = np.zeros((n, dim), dtype=np.float32)
    for st_b in range(0, n, batch_size):
        sel = order[st_b : st_b + batch_size]
        seq = int(mask_all[sel].sum(axis=1).max())
        ib, mb = ids_all[sel, :seq], mask_all[sel, :seq]
        x = _layer_norm(
            w_emb[ib] + p_emb[:seq] + t_emb, tensors["LayerNorm.weight"], tensors["LayerNorm.bias"]
        )
        m_add = (1.0 - mb[:, None, None, :]) * -10000.0
        for layer_idx in range(n_layers):
            x = _bert_layer(x, tensors, f"encoder.layer.{layer_idx}.", m_add, n_heads)
        emb = (
            x[:, 0, :]
            if pool == "cls"
            else (x * mb[:, :, None]).sum(axis=1) / np.maximum(1.0, mb.sum(axis=1, keepdims=True))
        )
        out_embs[sel] = emb / np.maximum(1e-9, np.linalg.norm(emb, axis=1, keepdims=True))
    return out_embs


def resolve_snapshot(hub_dir: str, repo_dir: str) -> str | None:
    """Snapshot của `repo_dir` trong HF hub: bản `refs/main` trỏ tới, không có thì bản đầu theo tên."""
    root = Path(hub_dir) / repo_dir
    ref = root / "refs" / "main"
    if ref.is_file():
        snap = root / "snapshots" / ref.read_text(encoding="utf-8").strip()
        if snap.is_dir():
            return str(snap)
    snaps = sorted((root / "snapshots").glob("*"))
    return str(snaps[0]) if snaps else None


def _save_new_embedding_cache(path: Path, **arrays: np.ndarray) -> None:
    """Công bố cache hoàn chỉnh, giữ file đã có nếu một tiến trình khác ghi trước."""
    with NamedTemporaryFile(dir=path.parent) as temporary:
        np.savez_compressed(temporary, **arrays)
        temporary.flush()
        with suppress(FileExistsError):
            path.hardlink_to(temporary.name)


def load_or_compute_title_embeddings(full: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Load cached MiniLM-L6 + BGE-small title embeddings or compute from local HF weights."""
    cache_path = Path(ARTIFACTS_DIR) / "title_embeddings_cache.npz"
    cache_exists = cache_path.exists()
    if cache_exists:
        with np.load(cache_path) as cache:
            if np.array_equal(cache["ids"], full["id"].values):
                return cache["emb_minilm"], cache["emb_bge"]
        log.warning(
            "Embedding cache %s does not match the current ids; recomputing without changing it.",
            cache_path,
        )

    hf_hub = HF_HUB_DIR
    minilm_snap = resolve_snapshot(hf_hub, "models--sentence-transformers--all-MiniLM-L6-v2")
    bge_snap = resolve_snapshot(hf_hub, "models--BAAI--bge-small-en-v1.5")
    missing = [
        name
        for name, snap in (("all-MiniLM-L6-v2", minilm_snap), ("bge-small-en-v1.5", bge_snap))
        if snap is None
    ]
    if missing:
        log.warning(
            "No usable cache %s and no snapshot of %s under %s: those embeddings are set to 0, "
            "so results will DIFFER from the reported submission (AUC ~0.80 -> ~0.76).",
            cache_path,
            ", ".join(missing),
            hf_hub,
        )
    if minilm_snap or bge_snap:
        log.warning(
            "Recomputing title embeddings from HuggingFace snapshots instead of the committed cache %s: "
            "the current tokenizer differs from the one that built that cache on titles with non-ASCII "
            "characters, so outputs will not be byte-identical to the submitted files.",
            cache_path,
        )
    texts_t = (full["venue"].str.upper() + ": " + full["clean_title"]).tolist()

    emb_minilm = (
        encode_bert_safetensors(texts_t, minilm_snap, max_len=32, pool="mean")
        if minilm_snap
        else np.zeros((len(full), 384), dtype=np.float32)
    )
    emb_bge = (
        encode_bert_safetensors(texts_t, bge_snap, max_len=32, pool="cls")
        if bge_snap
        else np.zeros((len(full), 384), dtype=np.float32)
    )
    if minilm_snap and bge_snap and not cache_exists:
        _save_new_embedding_cache(
            cache_path, ids=full["id"].values, emb_minilm=emb_minilm, emb_bge=emb_bge
        )
    return emb_minilm, emb_bge
