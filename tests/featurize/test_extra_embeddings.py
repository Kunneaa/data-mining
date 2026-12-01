"""Nguồn embedding bổ sung: encoder tiêu đề (cache float16, bỏ dấu, số head từ config) và cache ngoài."""

import logging

import numpy as np
import pandas as pd
import pytest

from paper_priority.modules.featurize import extra_embeddings, load_extra_embeddings


@pytest.fixture
def sandbox(tmp_path, monkeypatch, write_tiny_bert):
    hub = tmp_path / "hub"
    write_tiny_bert(
        hub / "models--x--tiny" / "snapshots" / "rev0", hidden=8, heads=2, words=["godel", "a"]
    )
    monkeypatch.setattr(extra_embeddings, "HF_HUB_DIR", str(hub))
    monkeypatch.setattr(extra_embeddings, "ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setitem(
        extra_embeddings.EXTRA_TITLE_ENCODERS, "tiny", ("models--x--tiny", "mean", "", False)
    )
    return tmp_path


FULL = pd.DataFrame({"id": [1, 2], "venue": ["kr", "kr"], "clean_title": ["Gödel a", "Godel A"]})


def test_title_encoder_strips_accents_and_caches(sandbox) -> None:
    emb = load_extra_embeddings(FULL, "tiny")
    assert emb.shape == (2, 8)  # hidden 8, 2 head -> head_dim 4 đọc từ config
    np.testing.assert_array_equal(emb[0], emb[1])  # "Gödel" và "Godel" cùng token
    assert (sandbox / "title_emb_tiny.npz").exists()
    np.testing.assert_array_equal(load_extra_embeddings(FULL, "tiny"), emb)  # lần 2 đọc cache


def test_title_encoder_preserves_cache_for_other_ids(sandbox) -> None:
    cache_path = sandbox / "title_emb_tiny.npz"
    np.savez(cache_path, ids=np.array([3, 4]), emb=np.ones((2, 1)))
    original = cache_path.read_bytes()

    assert load_extra_embeddings(FULL, "tiny").shape == (2, 8)
    assert cache_path.read_bytes() == original


def test_external_cache_fills_missing_rows_with_mean(sandbox, monkeypatch) -> None:
    (sandbox / "external").mkdir()
    emb = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float16)
    np.savez(
        sandbox / "external" / "ext.npz", ids=np.array([1, 2, 3]), emb=emb, has=np.array([1, 1, 0])
    )
    monkeypatch.setitem(extra_embeddings.EXTERNAL_EMBEDDINGS, "ext", "external/ext.npz")
    out = load_extra_embeddings(pd.DataFrame({"id": [1, 2, 3]}), "ext")
    np.testing.assert_allclose(out[2], [0.5, 0.5])


def test_unknown_block_raises() -> None:
    with pytest.raises(KeyError):
        load_extra_embeddings(FULL, "no_such_block")


def _two_revisions(hub, write_tiny_bert, repo="models--x--two"):
    """Hai snapshot khác trọng số; refs/main trỏ vào bản 'bbbb' (bản sau theo tên)."""
    root = hub / repo
    write_tiny_bert(root / "snapshots" / "aaaa", hidden=8, heads=2, words=["a"])
    write_tiny_bert(root / "snapshots" / "bbbb", hidden=8, heads=2, words=["a", "b", "c"])
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text("bbbb")
    return root / "snapshots" / "bbbb"


def test_encode_texts_uses_refs_main_snapshot(tmp_path, monkeypatch, write_tiny_bert) -> None:
    hub = tmp_path / "hub"
    main_snap = _two_revisions(hub, write_tiny_bert)
    monkeypatch.setattr(extra_embeddings, "HF_HUB_DIR", str(hub))
    got = extra_embeddings.encode_texts(["a b"], "models--x--two", "mean")
    want = extra_embeddings.encode_bert_safetensors(
        ["a b"], str(main_snap), max_len=64, batch_size=128, pool="mean"
    )
    np.testing.assert_allclose(got, want)


def test_external_cache_without_any_row_is_zero_not_nan(sandbox, monkeypatch, caplog) -> None:
    (sandbox / "external").mkdir()
    np.savez(
        sandbox / "external" / "none.npz",
        ids=np.array([1, 2]),
        emb=np.ones((2, 3), dtype=np.float16),
        has=np.array([0, 0]),
    )
    monkeypatch.setitem(extra_embeddings.EXTERNAL_EMBEDDINGS, "none", "external/none.npz")
    with caplog.at_level(logging.WARNING):
        out = load_extra_embeddings(pd.DataFrame({"id": [1, 2]}), "none")
    assert np.isfinite(out).all()
    assert "no rows" in caplog.text


def test_precomputed_cache_is_read_and_misalignment_gives_zeros(
    sandbox, monkeypatch, caplog
) -> None:
    emb = np.array([[0.6, 0.8], [1.0, 0.0]], dtype=np.float16)
    np.savez(sandbox / "title_emb_pre.npz", ids=np.array([1, 2]), emb=emb)
    monkeypatch.setitem(extra_embeddings.PRECOMPUTED_TITLE_EMBEDDINGS, "pre", "title_emb_pre.npz")
    np.testing.assert_allclose(load_extra_embeddings(FULL, "pre"), emb.astype(np.float32))
    with caplog.at_level(logging.WARNING):
        out = load_extra_embeddings(pd.DataFrame({"id": [2, 1]}), "pre")  # thứ tự id khác cache
    assert out.shape == (2, 1) and not out.any()
    assert "missing or misaligned" in caplog.text
