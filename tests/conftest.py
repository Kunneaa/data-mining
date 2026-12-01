"""Fixture dùng chung toàn project: bộ dữ liệu tổng hợp nhỏ có đủ 5 venue và 5 mức nhãn."""

import csv

import numpy as np
import pytest

TOPICS = [
    ("Answer Set Programming", 5.0),
    ("Logic Programming Semantics", 4.0),
    ("Knowledge Representation", 3.0),
    ("Model Checking", 2.0),
    ("Temporal Logic", 1.0),
]
AUTHORS = ["Ann Lee", "Bo Wu", "Cy Diaz", "Di Kim", "Ed Park", "Fay Ng", "Gu Li", "Hal Roe"]
VENUES = ["kr", "lpnmr", "cav", "lics", "iclp"]


@pytest.fixture(scope="session")
def toy_raw_dir(tmp_path_factory):
    """train.csv (80 bài), Test.csv (20 bài, kiểu thiếu dấu nháy như file thật), Submission.csv."""
    d = tmp_path_factory.mktemp("toy_raw")
    rng = np.random.default_rng(0)
    rows = []
    for i in range(100):
        topic, label = TOPICS[i % 5]
        suffix = ["Agents", "Robots", "Graphs", "Games"][i % 4]
        title = f"{topic} for {suffix} {['Revisited', 'Made Simple', 'at Scale'][i % 3]}."
        venue = VENUES[i % 5]
        doi = f"10.24963/kr.2020/{i}" if venue == "kr" else f"10.1007/978-3-030-{i % 3}_{i}"
        authors = ",".join(rng.choice(AUTHORS, 2, replace=False))
        rows.append((700 + 2 * i, title, venue, 2020 - i % 3, authors, doi, label))
    with (d / "train.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "title", "venue", "year", "authors", "doi", "Label"])
        w.writerows(rows[:80])
    test_lines = [",".join(map(str, r[:6])) for r in rows[80:]]
    (d / "Test.csv").write_text("id,title,venue,year,authors,doi\n" + "\n".join(test_lines) + "\n")
    (d / "Submission.csv").write_text("id,priority\n" + "".join(f"{r[0]},0\n" for r in rows[80:]))
    return d


@pytest.fixture(scope="session")
def toy(toy_raw_dir):
    """Bộ tổng hợp (tests/conftest.py) qua load_and_clean_data + biểu diễn không giám sát."""
    from paper_priority.modules.featurize import build_unsupervised_representations
    from paper_priority.modules.preprocessing import load_and_clean_data

    d = toy_raw_dir
    full, _ = load_and_clean_data(
        str(d / "train.csv"), str(d / "Test.csv"), str(d / "Submission.csv")
    )
    return full, build_unsupervised_representations(full)
