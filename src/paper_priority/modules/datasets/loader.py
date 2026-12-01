"""Đọc dữ liệu thô của cuộc thi, gồm Test.csv bị lỗi quote."""

import csv
from pathlib import Path

import pandas as pd

KNOWN_VENUES = {"iclp", "kr", "lpnmr", "cav", "lics"}
# id < 713 là toàn bộ ICLP + KR sớm, không có bài nào trong Test.csv; pool mục tiêu = id >= 713
TARGET_MIN_ID = 713


def parse_broken_test_csv(test_path: str) -> pd.DataFrame:
    """
    Venue-anchored CSV parser for Test.csv fixing unquoted commas in title and authors.
    """
    rows = []
    with Path(test_path).open(encoding="utf-8") as f:
        reader = list(csv.reader(f))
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
