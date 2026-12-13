"""Package V2: LightGBM, CatBoost và XGBoost trên đặc trưng khai phá và đặc trưng embedding.

  python scripts/package_v2/boosting.py title    # 3 mô hình trên đặc trưng tiêu đề và metadata
  python scripts/package_v2/boosting.py hybrid   # 8 mô hình trên toàn bộ đặc trưng (cần embeddings.py chạy trước)

Mỗi mô hình = ba bộ học (5 lớp, P(y > 1), gain). Số cây chọn trên 20% tách từ chính các hàng học, rồi fit lại
trên đủ hàng học: nhãn của fold giữ lại không tham gia.
"""

import sys
from collections.abc import Callable
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from graph_features import senior_features
from papers import SEED, Papers, expected_gain, load_features, load_papers, save_predictions
from sklearn.model_selection import train_test_split

ENRICHED_COLUMNS = [
    "oa_matched", "has_abstract", "abstract_n_words", "log_cited_by", "log_refs_count", "cites_per_year",
]  # fmt: skip


@dataclass(frozen=True)
class Recipe:
    """Siêu tham số của một nhóm mô hình; `n_bags` lượt seed, ba bộ học lệch seed nhau `task_step`."""

    lgb: dict
    cat: dict
    xgb: dict
    n_bags: dict[str, int]
    task_step: int


LGB = {
    "num_leaves": 23,
    "min_child_samples": 25,
    "subsample": 0.8,
    "subsample_freq": 1,
    "verbose": -1,
}
XGB = {"max_depth": 4, "subsample": 0.8, "early_stopping_rounds": 60, "tree_method": "hist"}
FIRST = Recipe(
    lgb=LGB | {"n_estimators": 1200, "learning_rate": 0.025, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 3.0},
    cat={"iterations": 1500, "learning_rate": 0.03, "depth": 5, "l2_leaf_reg": 6.0, "verbose": 0, "allow_writing_files": False},
    xgb=XGB | {"n_estimators": 1200, "learning_rate": 0.025, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 4.0,
               "min_child_weight": 8, "n_jobs": -1},
    n_bags={"lgb": 1, "catboost": 1, "xgb": 1},
    task_step=100,
)  # fmt: skip
BAGGED = Recipe(
    lgb=LGB | {"n_estimators": 1400, "learning_rate": 0.02, "colsample_bytree": 0.65, "reg_alpha": 1.2, "reg_lambda": 4.0},
    cat={"iterations": 1600, "learning_rate": 0.025, "depth": 5, "l2_leaf_reg": 7.0, "verbose": 0, "allow_writing_files": False},
    xgb=XGB | {"n_estimators": 1400, "learning_rate": 0.02, "colsample_bytree": 0.65, "reg_alpha": 1.2, "reg_lambda": 5.0,
               "min_child_weight": 10, "n_jobs": 4},
    n_bags={"lgb": 3, "catboost": 2, "xgb": 3},
    task_step=10,
)  # fmt: skip


def lightgbm_learners(recipe: Recipe, seeds: list[int]) -> tuple:
    multi, binary, gain = seeds
    return (
        lgb.LGBMClassifier(objective="multiclass", num_class=5, random_state=multi, **recipe.lgb),
        lgb.LGBMClassifier(objective="binary", random_state=binary, **recipe.lgb),
        lgb.LGBMRegressor(objective="regression", random_state=gain, **recipe.lgb),
    )


def catboost_learners(recipe: Recipe, seeds: list[int]) -> tuple:
    multi, binary, gain = seeds
    return (
        CatBoostClassifier(loss_function="MultiClass", random_seed=multi, **recipe.cat),
        CatBoostClassifier(loss_function="Logloss", random_seed=binary, **recipe.cat),
        CatBoostRegressor(loss_function="RMSE", random_seed=gain, **recipe.cat),
    )


def xgboost_learners(recipe: Recipe, seeds: list[int]) -> tuple:
    multi, binary, gain = seeds
    classes = {"objective": "multi:softprob", "num_class": 5, "eval_metric": "mlogloss"}
    return (
        xgb.XGBClassifier(random_state=multi, **classes, **recipe.xgb),
        xgb.XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", random_state=binary, **recipe.xgb
        ),
        xgb.XGBRegressor(
            objective="reg:squarederror", eval_metric="rmse", random_state=gain, **recipe.xgb
        ),
    )


LEARNERS: dict[str, Callable[[Recipe, list[int]], tuple]] = {
    "lgb": lightgbm_learners,
    "catboost": catboost_learners,
    "xgb": xgboost_learners,
}


def fit_with_inner_stop(family: str, model, data: tuple[np.ndarray, np.ndarray], label: np.ndarray):
    """Số cây dừng sớm trên 20% của các hàng học (phân tầng theo nhãn), rồi fit lại trên cả 100%."""
    x, target = data
    fit, stop = train_test_split(
        np.arange(len(x)), test_size=0.2, random_state=SEED, stratify=label
    )
    train, held = (x[fit], target[fit]), (x[stop], target[stop])
    params = model.get_params()
    if family == "lgb":
        quiet = [lgb.early_stopping(60, verbose=False)]
        model.fit(*train, eval_set=[held], callbacks=quiet)
        params["n_estimators"] = max(int(model.best_iteration_), 1)
    elif family == "xgb":
        model.fit(*train, eval_set=[held], verbose=False)
        params |= {"n_estimators": int(model.best_iteration) + 1, "early_stopping_rounds": None}
    else:
        model.fit(*train, eval_set=held, early_stopping_rounds=80, verbose=False)
        params["iterations"] = int(model.get_best_iteration()) + 1
    return type(model)(**params).fit(x, target)


def train_family(
    papers: Papers, features: pd.DataFrame, family: str, recipe: Recipe, name: str
) -> None:
    """Huấn luyện 5 fold x `n_bags` lượt seed và ghi dự đoán gain, worthwhile của mọi bài."""
    x = features.to_numpy().astype(np.float32)
    targets = (papers.label - 1, papers.worth.astype(int), papers.gain)
    gain, worth = np.zeros(len(x)), np.zeros(len(x))
    n_bags = recipe.n_bags[family]
    for bag in range(n_bags):
        for k, (fit, held_out) in enumerate(papers.fold_rows()):
            seeds = [SEED + 100 * bag + k + recipe.task_step * task for task in range(3)]
            multi, binary, reg = (
                fit_with_inner_stop(family, model, (x[fit], target[fit]), papers.label[fit])
                for model, target in zip(LEARNERS[family](recipe, seeds), targets, strict=True)
            )
            for rows, share in ((held_out, n_bags), (papers.test_rows, 5 * n_bags)):
                class_g, class_w = expected_gain(multi.predict_proba(x[rows]))
                direct_g = np.clip(reg.predict(x[rows]), 0.0, 1.0).astype(np.float64)
                direct_w = binary.predict_proba(x[rows])[:, 1].astype(np.float64)
                gain[rows] += (0.5 * direct_g + 0.5 * class_g) / share
                worth[rows] += (0.5 * direct_w + 0.5 * class_w) / share
    save_predictions(f"{family}_{name}", papers.n_train, gain, worth)


def main() -> None:
    mode = sys.argv[1]
    papers = load_papers(enriched=mode == "hybrid")
    title = load_features("title")
    if mode == "title":
        for family in LEARNERS:
            train_family(papers, title, family, FIRST, "title")
        return

    enriched = load_features("enriched")
    extra = enriched.filter(regex="^(tfidf_enriched_|cl_tfidf_|lex_abs_)").columns
    extra = [c for c in enriched if c in set(extra) | set(ENRICHED_COLUMNS)]
    neural = load_features("neural")

    def combine(columns: list[str], *more: pd.DataFrame) -> pd.DataFrame:
        blocks = [title, *more, enriched[columns].add_prefix("enr_"), neural]
        return pd.concat(blocks, axis=1, verify_integrity=True)

    first_columns = [c for c in enriched if c in {*extra, "n_authors_enriched"}]
    full = combine(first_columns)
    for family in LEARNERS:
        train_family(papers, full, family, FIRST, "hybrid")
    # không có điểm của các mô hình tuyến tính, để đa dạng hơn khi trộn
    raw = full.loc[:, ~full.columns.str.match("tfidf_title_|enr_tfidf_enriched_|emblin_")]
    for family in ("catboost", "xgb"):
        train_family(papers, raw, family, FIRST, "raw")
    bagged = combine(extra, senior_features(papers))
    for family in LEARNERS:
        train_family(papers, bagged, family, BAGGED, "bagged")


if __name__ == "__main__":
    main()
