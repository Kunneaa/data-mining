"""Đọc Test.csv thiếu dấu nháy quanh trường có dấu phẩy."""

import pytest

from paper_priority.modules.datasets import KNOWN_VENUES, TARGET_MIN_ID, parse_broken_test_csv

HEADER = "id,title,venue,year,authors,doi\n"


def test_rebuilds_rows_with_unquoted_commas_in_title_and_authors(tmp_path) -> None:
    path = tmp_path / "Test.csv"
    path.write_text(
        HEADER
        + "979,Explainable Planning Using ASP.,kr,2020,Van Nguyen,Tran Cao Son,10.24963/kr.2020/66\n"
        + "1106,Logic, Games, and Automata.,lics,2018,,https://www.semanticscholar.org/paper/abc\n",
        encoding="utf-8",
    )
    df = parse_broken_test_csv(str(path))
    assert df.to_dict("records") == [
        {
            "id": 979,
            "title": "Explainable Planning Using ASP.",
            "venue": "kr",
            "year": 2020,
            "authors": "Van Nguyen, Tran Cao Son",
            "doi": "10.24963/kr.2020/66",
        },
        {
            "id": 1106,
            "title": "Logic, Games, and Automata.",
            "venue": "lics",
            "year": 2018,
            "authors": "",
            "doi": "https://www.semanticscholar.org/paper/abc",
        },
    ]


def test_row_without_known_venue_raises(tmp_path) -> None:
    path = tmp_path / "Test.csv"
    path.write_text(HEADER + "5,Some Title,neurips,2020,A B,10.1/x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lacks a known venue"):
        parse_broken_test_csv(str(path))


def test_dataset_constants() -> None:
    assert sorted(KNOWN_VENUES) == ["cav", "iclp", "kr", "lics", "lpnmr"]
    assert TARGET_MIN_ID == 713  # id < 713: toàn bộ ICLP + KR sớm, không có trong Test.csv
