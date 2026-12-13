"""Làm sạch metadata và dựng bảng full (train + test) đã chuẩn hoá."""

import html
import re
from pathlib import Path

import numpy as np
import pandas as pd

from paper_priority.modules.datasets import parse_broken_test_csv


def clean_title(text: str) -> str:
    """Decode HTML entities and collapse redundant whitespace in titles."""
    decoded = html.unescape(str(text))
    return re.sub(r"\s+", " ", decoded).strip()


def parse_authors(authors_str: str) -> list[str]:
    """Parse and normalize comma-separated author names to lowercase."""
    if pd.isna(authors_str) or not str(authors_str).strip():
        return []
    decoded = html.unescape(str(authors_str))
    return [re.sub(r"\s+", " ", a.strip().lower()) for a in decoded.split(",") if a.strip()]


def parse_doi_struct(doi: str) -> tuple[str, int]:
    """Extract conference proceedings volume identifier and chapter/paper index from DOI."""
    doi_str = str(doi).strip()
    if "semanticscholar.org" in doi_str:
        return "s2", -1
    if "ceur-ws.org" in doi_str:
        return "ceur", -1
    patterns = [
        r"^(10\.1007/[^_]+)_(\d+)$",
        r"^(10\.24963/kr\.\d+)/(\d+)$",
        r"^(10\.1145/\d+)\.(\d+)$",
        r"^(10\.1109/[^.]+(?:\.\d+)?)\.(\d+)$",
        r"^(10\.4204/EPTCS\.\d+)\.(\d+)$",
    ]
    for pat in patterns:
        match = re.match(pat, doi_str, re.I)
        if match:
            return match.group(1).lower(), int(match.group(2))
    return doi_str.split("/")[0].lower(), -1


def extract_doi_prefix(doi: str) -> str:
    """Extract normalized publisher/source prefix from DOI or URL."""
    doi_str = str(doi).strip()
    if "semanticscholar" in doi_str:
        return "s2"
    if "ceur" in doi_str:
        return "ceur"
    return doi_str.split("/")[0].lower()


# (chuỗi con của DOI, hậu tố subvenue), xét theo thứ tự; không khớp → "other"
SUBVENUE_DOI_RULES = (
    ("semanticscholar.org", "s2"),
    ("ceur-ws.org", "ceur"),
    ("cavs", "ieee_cavs"),
    ("eptcs", "eptcs"),
    ("10.1007", "springer"),
    ("10.1109", "ieee"),
    ("10.1145", "acm"),
    ("10.24963", "ijcai_kr"),
    ("10.46298", "lmcs"),
    ("10.29007", "easychair"),
)


def get_subvenue(row: pd.Series) -> str:
    """Tách nhà xuất bản và hội nghị đi kèm theo DOI: `<venue>_<hậu tố>`."""
    doi = str(row["doi"]).lower()
    suffix = next((tag for key, tag in SUBVENUE_DOI_RULES if key in doi), "other")
    return f"{row['venue']}_{suffix}"


def add_venue_year_positions(full: pd.DataFrame) -> None:
    """Compute relative paper positions from the rows in the current cohort."""
    full["vy_min_id"] = full.groupby(["venue", "year"])["id"].transform("min")
    full["vy_max_id"] = full.groupby(["venue", "year"])["id"].transform("max")
    full["vy_dist_start"] = full["id"] - full["vy_min_id"]
    full["vy_dist_end"] = full["vy_max_id"] - full["id"]
    full["vy_rel_id"] = full["vy_dist_start"] / np.maximum(1, full["vy_max_id"] - full["vy_min_id"])


def load_and_clean_data(
    train_path: str, test_path: str, sub_path: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train, broken Test.csv, and submission ID template; normalize metadata; sort by id."""
    train = pd.read_csv(train_path)
    test = parse_broken_test_csv(test_path)
    sub = pd.read_csv(sub_path)

    if not (test["id"].values == sub["id"].values).all():
        raise ValueError("Test.csv IDs do not align identically with Submission.csv IDs.")

    train["is_test"] = 0
    test["is_test"] = 1
    test["Label"] = np.nan

    full = pd.concat([train, test], ignore_index=True).sort_values("id").reset_index(drop=True)
    full["has_no_author"] = (
        full["authors"].isna() | (full["authors"].astype(str).str.strip() == "")
    ).astype(float)
    full["clean_title"] = full["title"].apply(clean_title)
    full["author_list"] = full["authors"].apply(parse_authors)
    full["author_text"] = full["author_list"].apply(
        lambda lst: " ".join([a.replace(" ", "_") for a in lst])
    )
    full["doi_prefix"] = full["doi"].apply(extract_doi_prefix)
    full["subvenue"] = full.apply(get_subvenue, axis=1)
    parsed_doi = full["doi"].apply(parse_doi_struct)
    full["doi_vol"] = [item[0] for item in parsed_doi]
    full["doi_chap"] = [item[1] for item in parsed_doi]

    add_venue_year_positions(full)
    return full, sub


def load_competition_data(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`load_and_clean_data` trên ba file Kaggle của thư mục `data_dir`."""
    d = Path(data_dir)
    return load_and_clean_data(str(d / "train.csv"), str(d / "Test.csv"), str(d / "Submission.csv"))
