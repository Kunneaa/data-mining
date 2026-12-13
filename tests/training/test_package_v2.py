"""Package V2 (scripts/package_v2/): làm sạch bài báo, chia fold, và gộp dự đoán thành cache."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture
def papers_module(monkeypatch, toy_raw_dir):
    monkeypatch.syspath_prepend(str(SCRIPTS / "package_v2"))
    import papers

    monkeypatch.setattr(papers, "DATA_DIR", str(toy_raw_dir))
    return papers


def test_load_papers_puts_train_first_and_keeps_labels_out_of_the_table(papers_module):
    papers = papers_module.load_papers(enriched=False)

    assert papers.n_train == 80 and len(papers.table) == 100
    assert "Label" not in papers.table
    assert papers.test_rows.tolist() == list(range(80, 100))
    assert papers.table["abstract"].eq("").all() and papers.table["oa_matched"].eq(0).all()


def test_label_rounds_never_give_a_row_its_own_label(papers_module):
    papers = papers_module.load_papers(enriched=False)
    rounds = list(papers.label_rounds())

    assert all(not set(known) & set(rows) for known, rows in rounds)
    covered = np.concatenate([rows for _, rows in rounds])
    assert sorted(covered) == list(range(100))
    assert rounds[-1][0].tolist() == list(range(80))


def test_folds_keep_equal_titles_together(papers_module):
    rng = np.random.default_rng(0)
    titles = [f"paper {i // 2}" for i in range(200)]
    train = pd.DataFrame({"id": np.arange(700, 900), "venue": "kr", "title_key": titles})
    fold = papers_module.assign_folds(train, rng.integers(1, 6, size=200))

    assert set(fold) == {0, 1, 2, 3, 4}
    assert pd.Series(fold).groupby(titles).nunique().eq(1).all()


def test_cleaning_matches_names_titles_and_volumes(papers_module):
    assert papers_module.clean_title("Logic &amp;  Proofs ") == "Logic & Proofs"
    assert papers_module.title_key("A (New) Proof-System") == "a new proof system"
    assert papers_module.author_names(["José  Núñez", "X"]) == ["jose nunez"]
    assert papers_module.is_proceedings("Proceedings of the 10th Conference")
    assert papers_module.is_proceedings("Computer Aided Verification Conference, Part II")
    assert not papers_module.is_proceedings("Automated Verification of Programs")


def test_metadata_fills_only_missing_authors(papers_module):
    raw = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "title": ["One", "Two", "Three"],
            "venue": "KR ",
            "year": 2020,
            "authors": ["Ann Lee", None, None],
            "doi": ["10.1/a", None, None],
        }
    )
    table = papers_module.clean_papers(raw)
    record = {"oa_authors": ["Bo Wu"], "abstract": "A long enough abstract about answer sets."}
    papers_module.attach_metadata(table, {"1": record, "2": record})

    assert table["authors"].tolist() == [["ann lee"], ["bo wu"], []]
    assert table["has_abstract"].tolist() == [1, 1, 0]
    assert table["rich_text"].iloc[2] == "Venue: KR (2020). Title: Three"


def test_gain_from_classes_and_from_thresholds_agree(papers_module):
    probs = np.random.default_rng(1).dirichlet(np.ones(5), size=20)
    above = 1.0 - np.cumsum(probs, axis=1)[:, :4]

    for a, b in zip(
        papers_module.expected_gain(probs), papers_module.ordinal_gain(above), strict=True
    ):
        np.testing.assert_allclose(a, b)


def test_cache_builder_stacks_every_model_and_never_overwrites(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from build_partner_cache import MODELS, build

    work = tmp_path / "package_v2"
    work.mkdir()
    np.savez(work / "rows.npz", fold=np.zeros(3, dtype=np.int8))
    for i, name in enumerate(MODELS[1:], start=1):
        values = dict.fromkeys(("oof_g", "oof_u", "te_g", "te_u"), np.full(3, i / 100))
        np.savez(work / f"preds_{name}.npz", **values)
    with pytest.raises(SystemExit, match=MODELS[0]):
        build("toy", tmp_path)

    np.savez(work / f"preds_{MODELS[0]}.npz", **dict.fromkeys(values, np.full(3, 7.0)))
    cache = np.load(build("toy", tmp_path))
    assert cache["models"].tolist() == MODELS and len(MODELS) == 27
    assert cache["oof_g"].shape == (3, 27)
    assert cache["test_u"][0, 0] == 1.0  # cắt về [0, 1]
    with pytest.raises(SystemExit, match="exists"):
        build("toy", tmp_path)
