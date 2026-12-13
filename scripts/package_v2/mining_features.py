"""Package V2: luật kết hợp FP-Growth, cụm K-Means cầu và đặc trưng bảng tĩnh.

Phần dùng nhãn tính theo `Papers.label_rounds`: hàng train chỉ nhận nhãn của các fold khác.
"""

import re
from collections import Counter

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from papers import SEED, Papers
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

STOPWORDS = frozenset(
    re.findall(
        r"\w+",
        "a an the of for in and to with on by from via using based towards toward as at is are be over into under "
        "about through between without its their our new it this that we can paper approach method framework system "
        "systems analysis model models study case application applications problem problems",
    )
)
# nhóm từ khoá theo lĩnh vực, lấy từ phân tích khám phá
LEXICONS = {
    "asp_lp": r"\banswer set\b|\basp\b|\bprolog\b|\bdatalog\b|\bclingo\b|\bclasp\b|\blogic program|\bnonmonotonic\b|"
    r"\bstable model|\bdisjunctive\b|\bgrounding\b|\bgrounder\b|\bepistemic logic program|\baction language|\bcasp\b|"
    r"\bslp\b|\bconstraint logic",
    "neural_ai": r"\bneural\b|\bdeep\b|\bneurosymbolic\b|\bneuro-symbolic\b|\btransformer|\bllm|\blarge language model|"
    r"\bmachine learning\b|\breinforcement learning\b|\bdeep learning\b|\brelu\b|\bcnn\b|\bgnn\b|\bgraph neural\b|"
    r"\bembedding|\battention\b|\bgradient",
    "xai_explain": r"\bexplainab|\bexplaining\b|\bexplanation|\bxai\b|\binterpretab|\bcounterfactual|\bcontrastive\b|"
    r"\babductive\b|\bjustification|\bcausal|\bresponsible ai\b",
    "prob_uncertain": r"\bprobabilistic\b|\bbayesian\b|\bmarkov\b|\bstochastic\b|\buncertain|\bweighted model count|"
    r"\bwmc\b|\bsharpsat\b|\bstatistical\b|\bdistribution|\bentropy\b",
    "kr_planning_arg": r"\bplanning\b|\bscheduling\b|\btimetabling\b|\bmulti-agent\b|\bpath finding\b|\bmapf\b|"
    r"\bargumentation\b|\bontolog|\bknowledge graph|\bknowledge base|\bbelief revision\b|\bforgetting\b|"
    r"\bdescription logic|\bdiagnos|\breasoning\b",
    "formal_verif_low": r"\bquantum\b|\bhomotopy\b|\bcategory\b|\bcategorical\b|\btopos\b|\bfunctor|\bmonad\b|\bcoq\b|"
    r"\bisabelle\b|\blean\b|\bblockchain\b|\bsmart contract|\bethereum\b|\bbitcoin\b|\bcryptograph|\bconcurrent\b|"
    r"\bmemory model|\btso\b|\bweak memory\b|\bcache\b|\bhardware\b",
    "automata_smt_ltl": r"\bautomata\b|\bautomaton\b|\bbuchi\b|\bbüchi\b|\bltl\b|\bsmt\b|\bparity game|"
    r"\breactive synthesis\b|\btimed\b|\bpushdown\b|\bpetri net|\bmodel check|\bhigher-order\b|\blambda calculus\b|"
    r"\blinear logic\b|\bseparation logic\b|\btype theory\b|\btermination\b|\bdecidability\b",
}
POSITIVE_LEXICONS = ("asp_lp", "neural_ai", "xai_explain", "prob_uncertain", "kr_planning_arg")
NEGATIVE_LEXICONS = ("formal_verif_low", "automata_smt_ltl")

WORTH, NOT_WORTH, HIGH = "TGT:WORTHWHILE", "TGT:NOT_WORTHWHILE", "TGT:HIGH_45"
TARGETS = {
    WORTH: ("pos", 0.5),
    NOT_WORTH: ("neg", 0.4),
    HIGH: ("hi", 0.2),
}  # tên, confidence mặc định
MIN_ITEM_COUNT, MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT, RULES_PER_TARGET = 12, 0.010, 0.58, 1.12, 150
CLUSTER_KS, CLUSTER_PRIOR, CLUSTER_SHARPNESS = (15, 35), 10.0, 8.0

STATIC_COLUMNS = [
    "year", "n_authors", "authors_missing", "n_authors_enriched", "is_corrupt_doi", "is_proceedings", "is_invited",
    "is_short_paper", "is_tutorial", "has_colon", "has_question", "has_parens", "title_n_words", "title_n_chars",
    "title_upper_ratio", "vy_rel_pos", "vy_count", "vy_dist_from_start", "vy_dist_from_end", "oa_matched",
    "has_abstract", "abstract_n_words",
]  # fmt: skip
DOI_TYPES = (
    "semanticscholar", "doi_10.1007", "doi_10.24963", "doi_10.1109", "doi_10.1145", "doi_10.4204", "corrupt_ceur",
)  # fmt: skip


def paper_items(row) -> set[str]:
    """Giao dịch của một bài: venue, cờ, thời kỳ, nhóm từ khoá, từ trong tiêu đề, chủ đề."""
    era = "recent_2022plus" if row.year >= 2022 else "mid_2019_2021"
    if row.year <= 2018:
        era = "older_2016_2018"
    items = {f"V:{row.venue}", f"ERA:{era}"}
    flags = {
        "proceedings": row.is_proceedings,
        "short_paper": row.is_short_paper,
        "invited": row.is_invited,
    }
    items |= {f"FLAG:{name}" for name, on in flags.items() if on}
    text = f"{row.title_clean} {row.abstract}".lower()
    items |= {f"LEX:{name}" for name, pattern in LEXICONS.items() if re.search(pattern, text)}
    words = re.findall(r"[a-z][a-z0-9\-]{2,}", row.title_clean.lower())
    items |= {f"W:{word}" for word in words if word not in STOPWORDS}
    topics = (t.strip().lower() for t in row.topics.split(" ; "))
    return items | {f"TOPIC:{t[:45]}" for t in topics if t}


def mine_rules(baskets: list[set[str]], label: np.ndarray) -> pd.DataFrame:
    """Luật có vế phải là một mục tiêu duy nhất; mỗi mục tiêu giữ 150 luật có lift · sqrt(support) cao nhất."""
    counts = Counter(item for basket in baskets for item in basket)
    transactions = []
    for basket, y in zip(baskets, label, strict=True):
        goals = [NOT_WORTH if y == 1 else WORTH] + ([HIGH] if y >= 4 else [])
        transactions.append([i for i in sorted(basket) if counts[i] >= MIN_ITEM_COUNT] + goals)
    encoder = TransactionEncoder()
    onehot = pd.DataFrame(
        encoder.fit(transactions).transform(transactions), columns=encoder.columns_
    )
    frequent = fpgrowth(onehot, min_support=MIN_SUPPORT, use_colnames=True, max_len=3)
    rules = association_rules(frequent, metric="confidence", min_threshold=MIN_CONFIDENCE)
    goals = frozenset(TARGETS)
    keep = (
        rules["consequents"].map(lambda c: len(c) == 1 and c <= goals)
        & rules["antecedents"].map(lambda a: not a & goals)
        & (rules["lift"] >= MIN_LIFT)
    )
    rules = rules[keep].copy()
    rules["target"] = rules["consequents"].map(lambda c: next(iter(c)))
    rules["strength"] = rules["lift"] * np.sqrt(rules["support"])
    ranked = rules.sort_values("strength", ascending=False)
    return ranked.groupby("target", group_keys=False).head(RULES_PER_TARGET)


def match_rules(baskets: list[set[str]], rules: pd.DataFrame) -> np.ndarray:
    """(n, 13): với từng mục tiêu là max và TB confidence, max lift, số luật khớp; cuối cùng là điểm log-lift ròng."""
    parsed = list(
        zip(rules["antecedents"], rules["target"], rules["confidence"], rules["lift"], strict=True)
    )
    out = np.zeros((len(baskets), 4 * len(TARGETS) + 1))
    for i, basket in enumerate(baskets):
        score = {}
        for t, (target, (_, default)) in enumerate(TARGETS.items()):
            hits = [
                (conf, lift)
                for ante, goal, conf, lift in parsed
                if goal == target and ante <= basket
            ]
            confs, lifts = [c for c, _ in hits], [x for _, x in hits]
            out[i, 4 * t : 4 * t + 4] = [
                max(confs, default=default),
                np.mean(confs) if confs else default,
                max(lifts, default=1.0),
                len(hits),
            ]
            score[target] = sum(np.log(max(lift, 1.0)) * conf for conf, lift in hits)
        net = score[WORTH] + 1.5 * score[HIGH] - score[NOT_WORTH]
        out[i, -1] = np.tanh(net / 5.0)
    return out


def rule_features(papers: Papers) -> pd.DataFrame:
    baskets = [paper_items(row) for row in papers.table.itertuples()]
    stats = ("max_conf", "mean_conf", "max_lift", "count")
    cols = [f"arm_{name}_{stat}" for name, _ in TARGETS.values() for stat in stats]
    out = np.zeros((len(baskets), len(cols) + 1))
    for known, rows in papers.label_rounds():
        rules = mine_rules([baskets[i] for i in known], papers.label[known])
        out[rows] = match_rules([baskets[i] for i in rows], rules)
    return pd.DataFrame(out, columns=[*cols, "arm_net_loglift"])


def text_vectors(papers: Papers) -> np.ndarray:
    """LSA 80 chiều của TF-IDF trên `rich_text`, chuẩn hoá L2."""
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, max_features=12000, stop_words="english", sublinear_tf=True
    )
    x = tfidf.fit_transform(papers.table["rich_text"])
    return normalize(TruncatedSVD(n_components=80, random_state=SEED).fit_transform(x))


def cluster_features(papers: Papers, vectors: np.ndarray, tag: str) -> pd.DataFrame:
    """Cụm K-Means trên mọi bài (không nhãn), rồi tỷ lệ nhãn từng cụm: theo cụm của bài và theo trọng số mềm."""
    goals = (papers.gain, papers.worth, papers.high)
    blocks = []
    for k in CLUSTER_KS:
        km = KMeans(n_clusters=k, n_init=15, random_state=SEED)
        cluster = km.fit_predict(vectors)
        sim = vectors @ normalize(km.cluster_centers_).T
        soft = np.exp(CLUSTER_SHARPNESS * (sim - sim.max(axis=1, keepdims=True)))
        soft /= soft.sum(axis=1, keepdims=True)
        out = np.zeros((len(vectors), 8))
        out[:, 0], out[:, 1] = cluster, sim.max(axis=1)
        for known, rows in papers.label_rounds():
            rates = [_cluster_rates(goal[known], cluster[known], k) for goal in goals]
            out[rows, 2:5] = np.column_stack([rate[cluster[rows]] for rate in rates])
            out[rows, 5:8] = np.column_stack([soft[rows] @ rate for rate in rates])
        names = ["id", "max_sim"]
        names += [
            f"{kind}_{goal}" for kind in ("hard", "soft") for goal in ("gain", "worth", "hi45")
        ]
        blocks.append(pd.DataFrame(out, columns=[f"cl_{tag}_k{k}_{name}" for name in names]))
    return pd.concat(blocks, axis=1)


def _cluster_rates(goal: np.ndarray, cluster: np.ndarray, k: int) -> np.ndarray:
    """Trung bình `goal` của từng cụm, làm trơn về trung bình chung."""
    prior = goal.mean()
    members = [goal[cluster == c] for c in range(k)]
    return np.array([(m.sum() + CLUSTER_PRIOR * prior) / (len(m) + CLUSTER_PRIOR) for m in members])


def static_features(papers: Papers) -> pd.DataFrame:
    """Metadata, venue, loại DOI, loại ấn phẩm và số từ khoá lĩnh vực trong tiêu đề và abstract."""
    t = papers.table
    out = t[STATIC_COLUMNS].astype(np.float64)
    out["log_cited_by"] = np.log1p(t["oa_cited_by"])
    out["log_refs_count"] = np.log1p(t["oa_refs_count"])
    out["cites_per_year"] = t["oa_cited_by"] / np.maximum(2026 - t["year"], 1)
    for venue in ("cav", "iclp", "kr", "lics", "lpnmr"):
        out[f"venue_{venue}"] = (t["venue"] == venue).astype(np.float64)
    for kind in DOI_TYPES:
        out[f"doi_{kind}"] = (t["doi_type"] == kind).astype(np.float64)
    for kind in ("article", "book-chapter", "paratext", "proceedings-article"):
        out[f"oatype_{kind}"] = (t["oa_type"] == kind).astype(np.float64)
    for name, pattern in LEXICONS.items():
        for short, column in (("title", "title_clean"), ("abs", "abstract")):
            out[f"lex_{short}_{name}"] = (
                t[column].str.lower().map(lambda s, rx=re.compile(pattern): len(rx.findall(s)))
            )
    for short in ("title", "abs"):
        pos = sum(out[f"lex_{short}_{name}"] for name in POSITIVE_LEXICONS)
        neg = sum(out[f"lex_{short}_{name}"] for name in NEGATIVE_LEXICONS)
        out[f"lex_{short}_pos_sum"], out[f"lex_{short}_neg_sum"] = pos, neg
        out[f"lex_{short}_balance"] = pos - neg
    return out
