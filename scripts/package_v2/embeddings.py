"""Package V2: embedding SPECTER2 và BGE-large, k-NN và tâm lớp, mô hình tuyến tính và MLP đa mục tiêu.

python scripts/package_v2/embeddings.py   # cần linear_models.py title và metadata ngoài
"""

import numpy as np
import pandas as pd
import torch
from graph_features import session_features
from linear_models import flag_matrix, linear_predictions
from mining_features import cluster_features
from papers import (
    WORK_DIR,
    Papers,
    expected_gain,
    load_features,
    load_papers,
    ordinal_gain,
    save_features,
    save_predictions,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize
from torch import nn
from training_utils import combine_heads, multitask_loss, pick_device, set_seed
from transformers import AutoModel, AutoTokenizer

SPECTER2, BGE_LARGE = "allenai/specter2_base", "BAAI/bge-large-en-v1.5"
KNN_SHARPNESS, KNN_SIZES, VENUE_K = 15.0, (5, 15, 35, 75), 15
MLP_EPOCHS, MLP_BATCH, MLP_SEEDS, MLP_WIDTH, MLP_DROPOUT = 32, 64, (42, 142, 242), 384, 0.40


def encoder_inputs(table: pd.DataFrame) -> dict[str, tuple[str, int, int, list[str]]]:
    """khoá -> (encoder, số token tối đa, cỡ lô, văn bản)."""
    rows = list(table.itertuples())
    return {
        "specter2": (
            SPECTER2, 384, 64,
            [f"{r.title_clean} [SEP] {r.abstract[:1400] or r.topics}" for r in rows],
        ),
        "specter2_title": (SPECTER2, 96, 128, [f"{r.title_clean} [SEP] {r.venue.upper()}" for r in rows]),
        "bge_large": (BGE_LARGE, 384, 48, table["rich_text"].tolist()),
        "bge_title": (
            BGE_LARGE, 128, 128,
            [f"Venue: {r.venue.upper()} ({r.year}). Title: {r.title_clean}" for r in rows],
        ),
    }  # fmt: skip


@torch.no_grad()
def encode(key: str, model_name: str, max_length: int, batch: int, texts: list[str]) -> np.ndarray:
    """Vector [CLS] chuẩn hoá L2; đọc lại file đã ghi nếu có."""
    path = WORK_DIR / f"emb_{key}.npy"
    if path.exists():
        return np.load(path)
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, dtype=torch.float32).to(device).eval()
    vectors = []
    for start in range(0, len(texts), batch):
        tokens = tokenizer(
            texts[start : start + batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        cls = model(**tokens).last_hidden_state[:, 0]
        vectors.append(nn.functional.normalize(cls, p=2, dim=-1).cpu().numpy())
    out = np.vstack(vectors).astype(np.float32)
    np.save(path, out)
    return out


def neighbour_features(papers: Papers, embedding: np.ndarray, prefix: str) -> pd.DataFrame:
    """Cosine tới tâm từng lớp và k-NN có trọng số trong cả tập và trong venue; láng giềng không gồm kỷ yếu."""
    e = normalize(embedding.astype(np.float64))
    goals = np.column_stack([papers.gain, papers.worth, papers.high])
    venue = papers.table["venue"].to_numpy()
    research = papers.table["is_proceedings"].to_numpy() == 0
    out = np.zeros((len(e), 20))
    for known, rows in papers.label_rounds():
        ref = known[research[known]]
        label = papers.label[ref]
        members = [label == k for k in (1, 2, 3, 4, 5)] + [label >= 4]
        centres = np.array([e[ref][m].mean(axis=0) for m in members])
        centres /= np.linalg.norm(centres, axis=1, keepdims=True)
        to_centre = e[rows] @ centres.T
        out[rows, :5] = to_centre[:, :5]
        out[rows, 5:7] = to_centre[:, 4:] - to_centre[:, :1]
        sims = e[rows] @ e[ref].T
        for i, sim in zip(rows, sims, strict=True):
            out[i, 7:] = _knn_row(sim, goals[ref], venue[ref] == venue[i])
    names = [f"proto_sim_L{k}" for k in range(1, 6)] + ["proto_diff_5v1", "proto_diff_hi_v_1"]
    names += ["knn5_gain", "knn5_worth", "knn5_maxsim", "knn15_gain", "knn15_worth", "knn15_hi45"]
    names += ["knn35_gain", "knn35_worth", "knn75_gain", "knn75_worth"]
    names += ["vknn15_gain", "vknn15_worth", "vknn15_maxsim"]
    return pd.DataFrame(out, columns=[f"{prefix}_{name}" for name in names])


def _nearest(sim: np.ndarray, k: int) -> np.ndarray:
    """k chỉ số có độ giống cao nhất, giảm dần."""
    top = np.argpartition(-sim, min(k, len(sim) - 1))[:k]
    return top[np.argsort(-sim[top])]


def _weighted_goals(sim: np.ndarray, goals: np.ndarray) -> np.ndarray:
    weight = np.exp(KNN_SHARPNESS * (sim - sim[0]))
    return (weight / weight.sum()) @ goals


def _knn_row(sim: np.ndarray, goals: np.ndarray, same_venue: np.ndarray) -> list[float]:
    top = _nearest(sim, max(KNN_SIZES))
    g5, g15, g35, g75 = (_weighted_goals(sim[top[:k]], goals[top[:k]]) for k in KNN_SIZES)
    best = sim[top[0]]
    local = [*g15[:2], best]
    peers = np.where(same_venue)[0]
    if len(peers) >= 5:
        near = peers[_nearest(sim[peers], min(VENUE_K, len(peers)))]
        local = [*_weighted_goals(sim[near], goals[near])[:2], sim[near[0]]]
    return [*g5[:2], best, *g15, *g35[:2], *g75[:2], *local]


def embedding_linear(papers: Papers, embedding: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(gain, worthwhile) của LR 5 lớp, LR thứ bậc và Ridge trên embedding + venue, loại DOI, cờ."""
    kinds = OneHotEncoder(sparse_output=False).fit_transform(papers.table[["venue", "doi_type"]])
    unit = normalize(embedding.astype(np.float64))
    x = np.hstack([unit, kinds * 0.5, flag_matrix(papers.table) * 0.4])
    multi, ordinal, ridge = linear_predictions(papers, lambda _fit: x, c=1.0, alpha=5.0)
    (multi_g, multi_w), (ordinal_g, ordinal_w) = expected_gain(multi), ordinal_gain(ordinal)
    return 0.45 * ordinal_g + 0.35 * multi_g + 0.20 * ridge, 0.55 * ordinal_w + 0.45 * multi_w


class ResidualMLP(nn.Module):
    """Một khối residual; ba đầu ra: 5 lớp, P(y >= 2..5), gain."""

    def __init__(self, n_inputs: int, width: int = MLP_WIDTH, dropout: float = MLP_DROPOUT) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(n_inputs, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout)
        )
        self.block = nn.Sequential(
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.drop = nn.Dropout(dropout * 0.5)
        self.classes, self.ordinal, self.gain = (nn.Linear(width, n) for n in (5, 4, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        h = self.drop(nn.functional.gelu(h + self.block(h)))
        return self.classes(h), self.ordinal(h), torch.sigmoid(self.gain(h)).squeeze(-1)


def fit_mlp(x: np.ndarray, label: np.ndarray, device: torch.device) -> ResidualMLP:
    """Số epoch cố định, lấy epoch cuối: không chọn gì bằng fold giữ lại."""
    model = ResidualMLP(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MLP_EPOCHS)
    inputs, y = torch.from_numpy(x).to(device), torch.from_numpy(label).long().to(device)
    for _ in range(MLP_EPOCHS):
        order = torch.randperm(len(y), device=device)
        for start in range(0, len(y), MLP_BATCH):
            batch = order[start : start + MLP_BATCH]
            optimizer.zero_grad()
            multitask_loss(model(inputs[batch]), y[batch]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        schedule.step()
    return model.eval()


def mlp_predictions(papers: Papers, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(gain, worthwhile) trung bình 3 seed, 5 fold; chuẩn hoá đặc trưng học trên hàng học."""
    device = pick_device()
    gain, worth = np.zeros(len(x)), np.zeros(len(x))
    for seed in MLP_SEEDS:
        set_seed(seed)
        for fit, held_out in papers.fold_rows():
            scaler = StandardScaler().fit(x[fit])
            model = fit_mlp(scaler.transform(x[fit]).astype(np.float32), papers.label[fit], device)
            for rows, share in ((held_out, 1), (papers.test_rows, 5)):
                inputs = torch.from_numpy(scaler.transform(x[rows]).astype(np.float32)).to(device)
                with torch.no_grad():
                    g, w = combine_heads(model(inputs))
                gain[rows] += g / (share * len(MLP_SEEDS))
                worth[rows] += w / (share * len(MLP_SEEDS))
    return gain, worth


def main() -> None:
    papers = load_papers(enriched=True)
    emb = {key: encode(key, *spec) for key, spec in encoder_inputs(papers.table).items()}
    emb["concat"] = np.hstack(
        [emb["specter2"], emb["specter2_title"] * 0.85, emb["bge_large"], emb["bge_title"] * 0.85]
    )
    scores = {}
    for key, matrix in emb.items():
        scores[f"emblin_{key}_g"], scores[f"emblin_{key}_w"] = embedding_linear(papers, matrix)
    save_predictions(
        "emblin_concat", papers.n_train, scores["emblin_concat_g"], scores["emblin_concat_w"]
    )
    knn = {key: neighbour_features(papers, emb[key], key) for key in list(emb)[:4]}
    vectors = normalize(emb["concat"].astype(np.float64))
    neural = [*knn.values(), cluster_features(papers, vectors, "emb")]
    neural += [session_features(papers, vectors, "emb_"), pd.DataFrame(scores)]
    save_features("neural", pd.concat(neural, axis=1))

    title = load_features("title")
    title = title.loc[:, ~title.columns.str.startswith("tfidf_title_")]
    x = np.hstack([emb["concat"], title, knn["specter2"], knn["specter2_title"], knn["bge_title"]])
    save_predictions("mlp", papers.n_train, *mlp_predictions(papers, x))


if __name__ == "__main__":
    main()
