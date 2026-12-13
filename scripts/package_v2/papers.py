"""Package V2: đọc, chuẩn hoá bài báo, ghép metadata ngoài và chia 5 fold cho 27 mô hình.

Fold là StratifiedGroupKFold (seed 42), nhóm theo tiêu đề chuẩn hoá để bài trùng tiêu đề không nằm ở hai phía.
Mọi mô hình học trên các fold khác và dự đoán fold của mình; hàng test nhận trung bình 5 mô hình fold.
Trong thư mục này một mảng dự đoán luôn xếp hàng train trước (OOF), hàng test sau.
"""

import html
import json
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from paper_priority.modules.datasets import TARGET_MIN_ID, parse_broken_test_csv
from paper_priority.shared.config import ARTIFACTS_DIR, DATA_DIR

N_FOLDS, SEED = 5, 42
WORK_DIR = Path(ARTIFACTS_DIR) / "package_v2"  # embedding, đặc trưng và dự đoán; ngoài Git
METADATA_PATH = WORK_DIR / "openalex_enriched.json"  # scripts/package_v2/enrich_openalex.py

CORRUPT_CEUR_DOI = (
    "https://ceur-ws.org/vol-3799/abstract2gde24.pdf"  # DOI giữ chỗ ở 27 bài khác nhau
)
PROCEEDINGS_PATTERNS = [
    re.compile(pattern, re.I)
    for pattern in (
        r"\b(proceedings|front matter|table of contents|preface|conference organization|foreword|editorial)\b",
        r"(international conference on|annual acm/ieee symposium|computer aided verification\s*[-–]\s*\d+|"
        r"joint proceedings|proceedings of the|symposium on logic in computer science|"
        r"co-located with|numerical software verification\s*[-–]\s*\d+)",
        r"\b\d+(st|nd|rd|th)\s+(international\s+)?workshop\b|\bworkshop on\b.*\b(20\d\d|proceedings)\b",
    )
]
VOLUME_PART = re.compile(r"\b(part\s+[ivx]+|part\s+\d+)\s*\.?$", re.I)
VOLUME_WORD = re.compile(r"\b(conference|symposium|reasoning|verification|proceedings)\b", re.I)
TITLE_FLAGS = {
    "is_invited": r"\b(invited talk|invited paper|keynote|invited lecture|invited abstract)\b",
    "is_short_paper": r"\b(short paper|extended abstract|poster|tool paper|system description|project report|"
    r"doctoral consortium|demo paper|position paper)\b",
    "is_tutorial": r"\btutorial\b",
    "has_colon": ":",
    "has_question": r"\?",
    "has_parens": r"\(",
}


@dataclass(frozen=True)
class Papers:
    """Bảng bài báo (train rồi test, chỉ số 0..n-1), nhãn và fold của các hàng train."""

    table: pd.DataFrame
    label: np.ndarray
    fold: np.ndarray

    @property
    def n_train(self) -> int:
        return len(self.label)

    @property
    def test_rows(self) -> np.ndarray:
        return np.arange(self.n_train, len(self.table))

    @property
    def gain(self) -> np.ndarray:
        return (self.label - 1.0) / 4.0

    @property
    def worth(self) -> np.ndarray:
        return (self.label > 1).astype(np.float64)

    @property
    def high(self) -> np.ndarray:
        return (self.label >= 4).astype(np.float64)

    def fold_rows(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """(hàng học, hàng giữ lại) của từng fold."""
        for k in range(N_FOLDS):
            yield np.where(self.fold != k)[0], np.where(self.fold == k)[0]

    def label_rounds(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """(hàng có nhãn, hàng cần đặc trưng): từng fold cho hàng train, rồi toàn bộ train cho hàng test."""
        yield from self.fold_rows()
        yield np.arange(self.n_train), self.test_rows


def clean_title(text: object) -> str:
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", html.unescape(text))).strip()


def title_key(text: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", clean_title(text).lower()).strip()


def author_name(name: object) -> str:
    """Tên thường, bỏ dấu, để khớp giữa các nguồn."""
    if not isinstance(name, str):
        return ""
    decomposed = unicodedata.normalize("NFKD", html.unescape(name).strip())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\.\-]", " ", plain)).strip()


def author_names(names: list) -> list[str]:
    return [a for a in map(author_name, names) if len(a) >= 2]


def doi_type(doi: str) -> str:
    d = doi.lower()
    if not d:
        return "missing"
    if d == CORRUPT_CEUR_DOI:
        return "corrupt_ceur"
    if "semanticscholar.org" in d:
        return "semanticscholar"
    if d.startswith("10."):
        return "doi_" + d.split("/")[0]
    if d.startswith("http"):
        return "http_" + (d.split("/")[2] if d.count("/") >= 2 else "other")
    return "other"


def is_proceedings(title: str) -> bool:
    """Tuyển tập, lời tựa và tương tự: không phải bài nghiên cứu."""
    return any(p.search(title) for p in PROCEEDINGS_PATTERNS) or bool(
        VOLUME_PART.search(title) and VOLUME_WORD.search(title)
    )


def clean_papers(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw[["id", "venue", "year"]].astype({"id": int, "year": int})
    out["venue"] = out["venue"].astype(str).str.strip().str.lower()
    title = raw["title"].map(clean_title)
    doi = raw["doi"].fillna("").astype(str).str.strip()
    out["title_clean"], out["title_key"] = title, raw["title"].map(title_key)
    out["authors"] = raw["authors"].fillna("").astype(str).map(lambda s: author_names(s.split(",")))
    out["n_authors"] = out["authors"].map(len)
    out["authors_missing"] = (out["n_authors"] == 0).astype(int)
    out["doi_type"] = doi.map(doi_type)
    out["doi_clean"] = doi.where(doi.str.startswith("10."), "")
    out["is_corrupt_doi"] = (doi.str.lower() == CORRUPT_CEUR_DOI).astype(int)
    out["is_proceedings"] = title.map(is_proceedings).astype(int)
    for name, pattern in TITLE_FLAGS.items():
        rx = re.compile(pattern, re.I)
        out[name] = title.map(lambda s, rx=rx: int(bool(rx.search(s))))
    out["title_n_words"] = title.map(lambda s: len(s.split()))
    out["title_n_chars"] = title.str.len()
    out["title_upper_ratio"] = title.map(lambda s: sum(c.isupper() for c in s) / max(len(s), 1))
    return out


def add_block_positions(table: pd.DataFrame) -> None:
    """Vị trí bài trong khối (venue, year), tính trên id của cả train và test, không dùng nhãn."""
    ids = table.groupby(["venue", "year"])["id"]
    first, last = ids.transform("min"), ids.transform("max")
    table["vy_rel_pos"] = (table["id"] - first) / np.maximum(last - first, 1)
    table["vy_count"] = ids.transform("count")
    table["vy_dist_from_start"] = table["id"] - first
    table["vy_dist_from_end"] = last - table["id"]


def attach_metadata(table: pd.DataFrame, metadata: dict[str, dict]) -> None:
    """Abstract, chủ đề, từ khoá, trích dẫn (OpenAlex, Crossref) và `rich_text`; tác giả chỉ bù khi bài thiếu."""
    infos = [metadata.get(str(i)) for i in table["id"]]
    records = [info or {} for info in infos]
    table["oa_matched"] = [int(bool(info)) for info in infos]
    table["abstract"] = [r.get("abstract") or "" for r in records]
    table["has_abstract"] = (table["abstract"].str.len() > 30).astype(int)
    table["abstract_n_words"] = table["abstract"].map(lambda s: len(s.split()))
    table["topics"] = [" ; ".join(r.get("oa_topics") or []) for r in records]
    table["keywords"] = [
        " ; ".join((r.get("oa_concepts") or []) + (r.get("oa_keywords") or [])) for r in records
    ]
    table["oa_type"] = [r.get("oa_type") or "" for r in records]
    table["oa_cited_by"] = [int(r.get("cited_by_count") or 0) for r in records]
    table["oa_refs_count"] = [int(r.get("referenced_works_count") or 0) for r in records]
    table["authors"] = [
        names or author_names(r.get("oa_authors") or [])
        for names, r in zip(table["authors"], records, strict=True)
    ]
    table["n_authors_enriched"] = table["authors"].map(len)
    table["authors_text"] = table["authors"].map(", ".join)
    table["rich_text"] = [_rich_text(row) for row in table.itertuples()]


def _rich_text(row) -> str:
    parts = [f"Venue: {row.venue.upper()} ({row.year}).", f"Title: {row.title_clean}"]
    optional = (("Authors", row.authors_text), ("Topics", row.topics), ("Keywords", row.keywords))
    parts += [f"{name}: {text}." for name, text in optional if text]
    if row.abstract:
        parts.append(f"Abstract: {row.abstract[:1500]}")
    return " ".join(parts)


def assign_folds(train: pd.DataFrame, label: np.ndarray) -> np.ndarray:
    """Fold phân tầng theo (pool, venue, nhãn); tầng ít hơn 5 bài gộp về (pool, nhãn)."""
    pool = (train["id"] >= TARGET_MIN_ID).astype(int).astype(str)
    labels = pd.Series(label, index=train.index).astype(str)
    strata = pool + "_" + train["venue"] + "_" + labels
    rare = strata.map(strata.value_counts()) < N_FOLDS
    strata = strata.where(~rare, pool + "_" + labels)
    fold = np.full(len(train), -1)
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, held_out) in enumerate(splitter.split(train, strata, groups=train["title_key"])):
        fold[held_out] = k
    return fold


def load_papers(enriched: bool) -> Papers:
    """Bài train rồi bài test; `enriched` ghép metadata ngoài ở METADATA_PATH."""
    train = pd.read_csv(Path(DATA_DIR) / "train.csv")
    test = parse_broken_test_csv(str(Path(DATA_DIR) / "Test.csv"))
    table = pd.concat([clean_papers(train), clean_papers(test)], ignore_index=True)
    add_block_positions(table)
    attach_metadata(table, json.loads(METADATA_PATH.read_text("utf-8")) if enriched else {})
    label = train["Label"].to_numpy()
    return Papers(table, label, assign_folds(table.iloc[: len(train)], label))


def expected_gain(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(gain kỳ vọng, P(y > 1)) từ xác suất 5 lớp."""
    p = np.asarray(probs, dtype=np.float64)
    return p @ np.array([0.0, 0.25, 0.5, 0.75, 1.0]), 1.0 - p[:, 0]


def ordinal_gain(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(gain kỳ vọng, P(y > 1)) từ P(y >= 2..5): E[(y - 1) / 4] = tổng P(y >= k) / 4."""
    return 0.25 * probs.sum(axis=1), probs[:, 0]


def save_predictions(name: str, n_train: int, gain: np.ndarray, worth: np.ndarray) -> None:
    """Ghi preds_<name>.npz: gain và worthwhile, OOF ở hàng train, trung bình 5 fold ở hàng test."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        WORK_DIR / f"preds_{name}.npz",
        oof_g=gain[:n_train],
        oof_u=worth[:n_train],
        te_g=gain[n_train:],
        te_u=worth[n_train:],
    )
    print(f"saved preds_{name}.npz", flush=True)


def save_features(name: str, features: pd.DataFrame) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    features.to_pickle(WORK_DIR / f"features_{name}.pkl")


def load_features(name: str) -> pd.DataFrame:
    return pd.read_pickle(WORK_DIR / f"features_{name}.pkl")
