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


FIXED_CSV = (
    "id,title,venue,year,authors,doi,authors_list\n"
    '720,"Foo, Bar\'s Baz.",kr,2020,"Ann Lee,Bo Ray",10.1/x,"[\'Ann Lee\', \'Bo Ray\']"\n'
    "721,Solo.,cav,2021,,10.1/y,[]\n"
)


@pytest.mark.parametrize("name", ["Test.csv", "Test_fixed.csv"])
def test_fixed_kaggle_file_is_read_under_either_name(tmp_path, name) -> None:
    """Bản sửa quote (Kaggle, 04/12/2026) có thêm cột authors_list: DOI không được lấy từ cột cuối."""
    (tmp_path / name).write_text(FIXED_CSV, encoding="utf-8")

    df = parse_broken_test_csv(str(tmp_path / "Test.csv"))

    assert list(df.columns) == ["id", "title", "venue", "year", "authors", "doi"]
    assert df["id"].tolist() == [720, 721]
    assert df["title"].tolist() == ["Foo, Bar's Baz.", "Solo."]
    assert df["authors"].tolist() == ["Ann Lee,Bo Ray", ""]
    assert df["doi"].tolist() == ["10.1/x", "10.1/y"]
