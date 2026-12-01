"""Hồi quy: thiếu/lệch cache embedding phải cảnh báo, không im lặng và không crash."""

import glob
import logging

import numpy as np
import pandas as pd
import pytest

from paper_priority.modules.featurize import embeddings, load_or_compute_title_embeddings

FULL = pd.DataFrame({"id": [1, 2], "venue": ["kr", "cav"], "clean_title": ["A", "B"]})


@pytest.fixture
def no_models(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    hub.mkdir()
    monkeypatch.setattr(embeddings, "ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setattr(embeddings, "HF_HUB_DIR", str(hub))
    return tmp_path


def test_missing_cache_and_snapshots_warns_and_returns_zeros(no_models, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        emb_minilm, emb_bge = load_or_compute_title_embeddings(FULL)
    assert emb_minilm.shape == (2, 384)
    assert not emb_minilm.any()
    assert not emb_bge.any()
    assert "DIFFER" in caplog.text


def test_cache_with_other_ids_is_recomputed_not_crashing(no_models, caplog) -> None:
    np.savez(
        no_models / "title_embeddings_cache.npz",
        ids=np.arange(3),
        emb_minilm=np.ones((3, 384)),
        emb_bge=np.ones((3, 384)),
    )
    with caplog.at_level(logging.WARNING):
        emb_minilm, _ = load_or_compute_title_embeddings(FULL)
    assert emb_minilm.shape == (2, 384)
    assert "does not match" in caplog.text


def test_recompute_from_snapshots_warns_not_byte_identical(
    no_models, write_tiny_bert, caplog
) -> None:
    hub = no_models / "hub"
    for repo in (
        "models--sentence-transformers--all-MiniLM-L6-v2",
        "models--BAAI--bge-small-en-v1.5",
    ):
        write_tiny_bert(hub / repo / "snapshots" / "rev0")
    cache_path = no_models / "title_embeddings_cache.npz"
    np.savez(cache_path, ids=np.array([3, 4]), emb_minilm=np.ones((2, 1)), emb_bge=np.ones((2, 1)))
    original = cache_path.read_bytes()
    with caplog.at_level(logging.WARNING):
        emb_minilm, emb_bge = load_or_compute_title_embeddings(FULL)
    assert emb_minilm.shape == emb_bge.shape == (2, 384)
    assert cache_path.read_bytes() == original
    assert "byte-identical" in caplog.text


def test_recompute_from_hf_snapshots_without_cache(no_models, write_tiny_bert) -> None:
    hub = no_models / "hub"
    for repo in (
        "models--sentence-transformers--all-MiniLM-L6-v2",
        "models--BAAI--bge-small-en-v1.5",
    ):
        write_tiny_bert(hub / repo / "snapshots" / "rev0")
    emb_minilm, emb_bge = load_or_compute_title_embeddings(FULL)
    for emb in (emb_minilm, emb_bge):
        assert emb.shape == (2, 384)
        np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, rtol=1e-5)
    assert (no_models / "title_embeddings_cache.npz").exists()


def test_default_encoders_use_refs_main_snapshot(no_models, write_tiny_bert, monkeypatch) -> None:
    real_glob = (
        glob.glob
    )  # thứ tự glob tuỳ hệ thống file (APFS: bbbb trước aaaa); giả lập thứ tự tên
    monkeypatch.setattr(glob, "glob", lambda pattern, **kw: sorted(real_glob(pattern, **kw)))
    hub = no_models / "hub"
    for repo in (
        "models--sentence-transformers--all-MiniLM-L6-v2",
        "models--BAAI--bge-small-en-v1.5",
    ):
        write_tiny_bert(hub / repo / "snapshots" / "aaaa", words=["kr", "cav", ":", "a"])
        write_tiny_bert(hub / repo / "snapshots" / "bbbb")
        (hub / repo / "refs").mkdir()
        (hub / repo / "refs" / "main").write_text("bbbb")
    emb_minilm, _ = load_or_compute_title_embeddings(FULL)
    texts = ["KR: A", "CAV: B"]
    want = embeddings.encode_bert_safetensors(
        texts,
        str(hub / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots" / "bbbb"),
        max_len=32,
        pool="mean",
    )
    np.testing.assert_allclose(emb_minilm, want)
