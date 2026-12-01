"""Fixture dùng chung: checkpoint BERT tí hon (safetensors + vocab + config) cho test encoder."""

import numpy as np
import pytest


def _write_tiny_bert(
    snap, hidden: int = 384, heads: int = 12, words=("kr", "cav", ":", "a", "b")
) -> None:
    """Checkpoint BERT 1 lớp, trọng số ngẫu nhiên, đặt tên tensor như HF (`embeddings.*`)."""
    import json
    import struct

    snap.mkdir(parents=True)
    vocab = (
        ["[PAD]"] + [f"[unused{i}]" for i in range(99)] + ["[UNK]", "[CLS]", "[SEP]"] + list(words)
    )
    (snap / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    (snap / "config.json").write_text(json.dumps({"num_attention_heads": heads}))
    rng = np.random.default_rng(0)
    inter = 16
    shapes = {
        "embeddings.word_embeddings.weight": (len(vocab), hidden),
        "embeddings.position_embeddings.weight": (64, hidden),
        "embeddings.token_type_embeddings.weight": (2, hidden),
        "embeddings.LayerNorm.weight": (hidden,),
        "embeddings.LayerNorm.bias": (hidden,),
    }
    pf = "encoder.layer.0."
    for name in ("query", "key", "value"):
        shapes[f"{pf}attention.self.{name}.weight"] = (hidden, hidden)
        shapes[f"{pf}attention.self.{name}.bias"] = (hidden,)
    shapes[f"{pf}attention.output.dense.weight"] = (hidden, hidden)
    shapes[f"{pf}intermediate.dense.weight"] = (inter, hidden)
    shapes[f"{pf}output.dense.weight"] = (hidden, inter)
    for name, dim in (("attention.output.dense", hidden), ("intermediate.dense", inter)):
        shapes[f"{pf}{name}.bias"] = (dim,)
    for name in ("attention.output.LayerNorm", "output.LayerNorm"):
        shapes[f"{pf}{name}.weight"] = (hidden,)
        shapes[f"{pf}{name}.bias"] = (hidden,)
    shapes[f"{pf}output.dense.bias"] = (hidden,)
    header, blobs, offset = {}, [], 0
    for name, shape in shapes.items():
        data = (rng.standard_normal(shape) * 0.05).astype(np.float32).tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(shape),
            "data_offsets": [offset, offset + len(data)],
        }
        blobs.append(data)
        offset += len(data)
    head = json.dumps(header).encode()
    (snap / "model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


@pytest.fixture
def write_tiny_bert():
    return _write_tiny_bert
