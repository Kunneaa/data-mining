"""Package V2: mô hình tuyến tính TF-IDF và bảng đặc trưng khai phá cho tầng boosting.

python scripts/package_v2/linear_models.py title      # tiêu đề và metadata của cuộc thi
python scripts/package_v2/linear_models.py enriched   # thêm abstract, chủ đề, từ khoá
"""

import sys
from collections.abc import Callable

import numpy as np
import pandas as pd
from graph_features import author_features, session_features
from mining_features import cluster_features, rule_features, static_features, text_vectors
from papers import (
    SEED,
    WORK_DIR,
    Papers,
    expected_gain,
    load_papers,
    ordinal_gain,
    save_features,
    save_predictions,
)
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import OneHotEncoder, normalize

FLAG_COLUMNS = ["is_short_paper", "is_invited", "is_tutorial", "authors_missing"]
MatrixFn = Callable[[np.ndarray], tuple]  # hàng học -> ma trận của mọi bài


def flag_matrix(table: pd.DataFrame) -> np.ndarray:
    year = (table["year"].to_numpy() - 2020.0) / 5.0
    return np.column_stack([year, table["is_proceedings"] * 2.5, table[FLAG_COLUMNS]])


def linear_predictions(
    papers: Papers, matrix: MatrixFn, c: float, alpha: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(P 5 lớp, P(y >= 2..5), gain Ridge) cho mọi bài: OOF ở hàng train, TB 5 fold ở hàng test."""
    n, test = len(papers.table), papers.test_rows
    multi, ordinal, ridge = np.zeros((n, 5)), np.zeros((n, 4)), np.zeros(n)

    def logistic(target: np.ndarray) -> LogisticRegression:
        return LogisticRegression(C=c, max_iter=1000, random_state=SEED).fit(x[fit], target[fit])

    for fit, held_out in papers.fold_rows():
        x = matrix(fit)
        classes = logistic(papers.label)
        above = [logistic((papers.label >= k).astype(int)) for k in (2, 3, 4, 5)]
        gain = Ridge(alpha=alpha, random_state=SEED).fit(x[fit], papers.gain[fit])
        for rows, share in ((held_out, 1.0), (test, 5.0)):
            multi[rows] += classes.predict_proba(x[rows]) / share
            ordinal[rows] += (
                np.column_stack([m.predict_proba(x[rows])[:, 1] for m in above]) / share
            )
            ridge[rows] += np.clip(gain.predict(x[rows]), 0.0, 1.0) / share
    return multi, ordinal, ridge


def tfidf_matrix(papers: Papers, text_column: str) -> MatrixFn:
    """TF-IDF từ, ký tự, tác giả + one-hot venue và loại DOI + cờ; từ vựng và IDF chỉ học trên hàng học."""
    t = papers.table
    parts = (
        (text_column, 1.0, {"ngram_range": (1, 3), "min_df": 2, "max_features": 25000, "strip_accents": "unicode"}),
        ("title_clean", 0.6, {"analyzer": "char_wb", "ngram_range": (3, 5), "min_df": 4, "max_features": 30000}),
        ("authors_text", 0.9, {"token_pattern": r"[^,]+", "min_df": 2}),
    )  # fmt: skip
    flags = csr_matrix(flag_matrix(t))

    def build(fit: np.ndarray) -> csr_matrix:
        blocks = []
        for column, scale, params in parts:
            vectorizer = TfidfVectorizer(sublinear_tf=True, **params).fit(t[column].iloc[fit])
            blocks.append(vectorizer.transform(t[column]) * scale)
        kinds = t[["venue", "doi_type"]]
        onehot = OneHotEncoder(handle_unknown="ignore").fit(kinds.iloc[fit])
        return hstack([*blocks, onehot.transform(kinds) * 0.8, flags]).tocsr()

    return build


def main() -> None:
    mode = sys.argv[1]
    papers = load_papers(enriched=mode == "enriched")
    text_column = "rich_text" if mode == "enriched" else "title_clean"
    multi, ordinal, ridge = linear_predictions(
        papers, tfidf_matrix(papers, text_column), c=1.2, alpha=3.0
    )
    ordinal_g, ordinal_w = ordinal_gain(ordinal)
    save_predictions(f"{mode}_tfidf_ord", papers.n_train, ordinal_g, ordinal_w)
    save_predictions(f"{mode}_tfidf_ridge", papers.n_train, ridge, ordinal_w)

    multi_g, multi_w = expected_gain(multi)
    scores = {"mc_g": multi_g, "mc_u": multi_w, "ord_g": ordinal_g, "ord_u": ordinal_w}
    scores |= {
        "ord_p3": ordinal[:, 1],
        "ord_p4": ordinal[:, 2],
        "ord_p5": ordinal[:, 3],
        "ridge_g": ridge,
    }
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=10000, stop_words="english")
    session_vectors = normalize(tfidf.fit_transform(papers.table["rich_text"])).toarray()
    blocks = [
        static_features(papers),
        rule_features(papers),
        cluster_features(papers, text_vectors(papers), "tfidf"),
        author_features(papers),
        session_features(papers, session_vectors),
        pd.DataFrame(scores).add_prefix(f"tfidf_{mode}_"),
    ]
    save_features(mode, pd.concat(blocks, axis=1))
    if mode == "title":  # id, fold và cờ kỷ yếu cho scripts/build_partner_cache.py
        n, t = papers.n_train, papers.table
        proc = t["is_proceedings"].to_numpy().astype(np.int8)
        ids = t["id"].to_numpy()
        rows = {"train_ids": ids[:n], "test_ids": ids[n:], "fold": papers.fold.astype(np.int8)}
        np.savez(WORK_DIR / "rows.npz", **rows, train_is_proc=proc[:n], test_is_proc=proc[n:])


if __name__ == "__main__":
    main()
