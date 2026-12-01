"""Làm sạch metadata và dựng bảng full train + test."""

import numpy as np
import pandas as pd
import pytest

from paper_priority.modules.preprocessing import (
    clean_title,
    extract_doi_prefix,
    get_subvenue,
    load_and_clean_data,
    parse_authors,
    parse_doi_struct,
)


def test_clean_title_unescapes_html_and_collapses_whitespace() -> None:
    assert clean_title("Logic &amp; Games:\n  a   Survey ") == "Logic & Games: a Survey"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (np.nan, []),
        ("", []),
        ("Ren&eacute; Thomas,  BOB  Jones ,", ["rené thomas", "bob jones"]),
    ],
)
def test_parse_authors(raw, expected) -> None:
    assert parse_authors(raw) == expected


@pytest.mark.parametrize(
    ("doi", "volume", "chapter"),
    [
        ("10.1007/978-3-031-37709-9_12", "10.1007/978-3-031-37709-9", 12),
        ("10.24963/kr.2020/66", "10.24963/kr.2020", 66),
        ("10.1145/3209108.3209150", "10.1145/3209108", 3209150),
        ("10.1109/LICS.2019.8785670", "10.1109/lics.2019", 8785670),
        ("10.4204/EPTCS.385.12", "10.4204/eptcs.385", 12),
        ("https://www.semanticscholar.org/paper/abc", "s2", -1),
        ("https://ceur-ws.org/Vol-1/p.pdf", "ceur", -1),
        ("10.46298/lmcs-19(1:5)2023", "10.46298", -1),
    ],
)
def test_parse_doi_struct(doi, volume, chapter) -> None:
    assert parse_doi_struct(doi) == (volume, chapter)


@pytest.mark.parametrize(
    ("doi", "prefix"),
    [
        ("https://www.semanticscholar.org/paper/abc", "s2"),
        ("https://ceur-ws.org/Vol-1/p.pdf", "ceur"),
        ("10.1007/978-3-031-1_2", "10.1007"),
    ],
)
def test_extract_doi_prefix(doi, prefix) -> None:
    assert extract_doi_prefix(doi) == prefix


@pytest.mark.parametrize(
    ("venue", "doi", "subvenue"),
    [
        ("cav", "10.1109/CAVS51000.2020.9334611", "cav_ieee_cavs"),
        ("cav", "10.1007/978-3-031-1_2", "cav_springer"),
        ("cav", "10.4204/EPTCS.385.1", "cav_eptcs"),
        ("kr", "https://www.semanticscholar.org/paper/x", "kr_s2"),
        ("lics", "10.1145/1.2", "lics_acm"),
        ("cav", "10.99999/x", "cav_other"),
    ],
)
def test_get_subvenue_separates_publishers(venue, doi, subvenue) -> None:
    assert get_subvenue(pd.Series({"venue": venue, "doi": doi})) == subvenue


@pytest.fixture
def raw_files(tmp_path):
    (tmp_path / "train.csv").write_text(
        "id,title,venue,year,authors,doi,Label\n"
        '2,B &amp; C,kr,2020,"Ann Lee, Bo Wu",10.24963/kr.2020/2,4\n'
        "0,A,kr,2020,,10.24963/kr.2020/1,1\n",
        encoding="utf-8",
    )
    (tmp_path / "Test.csv").write_text(
        "id,title,venue,year,authors,doi\n1,Middle, Paper,kr,2020,Ann Lee,10.24963/kr.2020/3\n",
        encoding="utf-8",
    )
    (tmp_path / "Submission.csv").write_text("id,priority\n1,0\n", encoding="utf-8")
    return tmp_path


def test_load_and_clean_data_builds_sorted_frame(raw_files) -> None:
    full, sub = load_and_clean_data(
        str(raw_files / "train.csv"), str(raw_files / "Test.csv"), str(raw_files / "Submission.csv")
    )
    assert full["id"].tolist() == [0, 1, 2]
    assert full["is_test"].tolist() == [0, 1, 0]
    assert np.isnan(full.loc[1, "Label"])
    assert full["has_no_author"].tolist() == [1.0, 0.0, 0.0]
    assert full.loc[2, "clean_title"] == "B & C"
    assert full.loc[2, "author_list"] == ["ann lee", "bo wu"]
    assert full.loc[1, "title"] == "Middle, Paper"
    assert full["vy_rel_id"].tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert sub["id"].tolist() == [1]


def test_load_and_clean_data_rejects_misaligned_template(raw_files) -> None:
    (raw_files / "Submission.csv").write_text("id,priority\n9,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="do not align"):
        load_and_clean_data(
            str(raw_files / "train.csv"),
            str(raw_files / "Test.csv"),
            str(raw_files / "Submission.csv"),
        )
