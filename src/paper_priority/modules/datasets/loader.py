"""Đọc dữ liệu thô của cuộc thi, gồm Test.csv bị lỗi quote và Test_fixed.csv (bản sửa trên Kaggle từ 04/12/2026)."""

import csv
from pathlib import Path

import pandas as pd

KNOWN_VENUES = {"iclp", "kr", "lpnmr", "cav", "lics"}
# id < 713 là toàn bộ ICLP + KR sớm, không có bài nào trong Test.csv; pool mục tiêu = id >= 713
TARGET_MIN_ID = 713
FIXED_NAME = "Test_fixed.csv"
COLUMNS = ["id", "title", "venue", "year", "authors", "doi"]


def parse_broken_test_csv(test_path: str) -> pd.DataFrame:
    """
    Venue-anchored CSV parser for Test.csv fixing unquoted commas in title and authors.

    Không có Test.csv thì đọc Test_fixed.csv cạnh nó. Bản sửa (nhận ra bằng cột authors_list) đã đủ dấu
    nháy nên đọc thẳng; hai bản cho cùng đặc trưng sau bước làm sạch.
    """
    path = Path(test_path)
    if not path.exists() and path.with_name(FIXED_NAME).exists():
        path = path.with_name(FIXED_NAME)
    with path.open(encoding="utf-8") as f:
        reader = list(csv.reader(f))
    if "authors_list" in reader[0]:
        return pd.read_csv(path, keep_default_na=False)[COLUMNS]
    rows = []
    for line_idx, raw_row in enumerate(reader[1:], start=2):
        venue_indices = [idx for idx, val in enumerate(raw_row) if val in KNOWN_VENUES]
        if not venue_indices:
            raise ValueError(f"Line {line_idx} in {test_path} lacks a known venue: {raw_row}")
        v_idx = venue_indices[0]
        rows.append(
            {
                "id": int(raw_row[0]),
                "title": ",".join(raw_row[1:v_idx]),
                "venue": raw_row[v_idx],
                "year": int(raw_row[v_idx + 1]),
                "authors": ", ".join(raw_row[v_idx + 2 : -1]),
                "doi": raw_row[-1],
            }
        )
    return pd.DataFrame(rows)
