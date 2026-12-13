"""Package V2: fine-tune 10 encoder, mỗi encoder 5 fold, ba đầu ra (5 lớp, thứ bậc, gain).

  python scripts/package_v2/finetune.py specter2_title   # khoá trong MODELS

Số epoch cố định, lấy epoch cuối: không chọn gì bằng fold giữ lại. Chạy ở float32 trên mọi thiết bị (không autocast);
trên MPS kết quả không tái lập từng bit.
"""

import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from papers import SEED, Papers, load_papers, save_predictions
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from training_utils import Heads, combine_heads, multitask_loss, pick_device, set_seed
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

SPECTER2, SCIBERT = "allenai/specter2_base", "allenai/scibert_scivocab_uncased"
BGE, E5, UAE = "BAAI/bge-large-en-v1.5", "intfloat/e5-large-v2", "WhereIsAI/UAE-Large-V1"
EPOCHS, LR_HEAD, WEIGHT_DECAY, WARMUP, DROPOUT = 5, 1e-4, 0.01, 0.12, 0.20
FLAG_NAMES = {
    "is_proceedings": "PROCEEDINGS_VOLUME",
    "is_short_paper": "SHORT_PAPER",
    "is_invited": "INVITED_TALK",
    "is_tutorial": "TUTORIAL",
}


@dataclass(frozen=True)
class FineTune:
    """Encoder, kiểu văn bản đầu vào, learning rate, số token tối đa, cỡ lô và số lô cộng dồn gradient."""

    encoder: str
    text: str  # title: tiêu đề + tác giả; context: chủ đề, abstract ngắn, phiên; full: tác giả, chủ đề, abstract
    lr: float
    max_length: int
    batch: int
    accumulate: int


MODELS = {
    "specter2_title": FineTune(SPECTER2, "title", 2.5e-5, 112, 32, 1),
    "scibert_title": FineTune(SCIBERT, "title", 2.5e-5, 112, 32, 1),
    "specter2_context": FineTune(SPECTER2, "context", 2.5e-5, 208, 24, 1),
    "specter2_full": FineTune(SPECTER2, "full", 2.5e-5, 320, 16, 2),
    "scibert_full": FineTune(SCIBERT, "full", 2.5e-5, 320, 16, 2),
    "bge_large_title": FineTune(BGE, "title", 1.5e-5, 112, 16, 2),
    "e5_large_title": FineTune(E5, "title", 1.5e-5, 112, 16, 2),
    "uae_large_title": FineTune(UAE, "title", 1.5e-5, 112, 16, 2),
    "bge_large_context": FineTune(BGE, "context", 1.5e-5, 208, 12, 3),
    "e5_large_context": FineTune(E5, "context", 1.5e-5, 208, 12, 3),
}


class MultiTaskEncoder(nn.Module):
    """[CLS] và trung bình token -> ba đầu ra, mỗi đầu ra trung bình 4 lớp dropout."""

    def __init__(self, encoder: str) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(encoder, dtype=torch.float32)
        width = 2 * self.backbone.config.hidden_size
        self.norm = nn.LayerNorm(width)
        self.dropouts = nn.ModuleList([nn.Dropout(DROPOUT + 0.05 * i) for i in range(4)])
        self.classes, self.ordinal, self.gain = (nn.Linear(width, n) for n in (5, 4, 1))

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, types: torch.Tensor) -> Heads:
        hidden = self.backbone(
            input_ids=ids, attention_mask=mask, token_type_ids=types
        ).last_hidden_state
        m = mask.unsqueeze(-1).float()
        mean = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
        feature = self.norm(torch.cat([hidden[:, 0], mean], dim=-1))
        n = len(self.dropouts)
        classes = sum(self.classes(drop(feature)) for drop in self.dropouts) / n
        ordinal = sum(self.ordinal(drop(feature)) for drop in self.dropouts) / n
        gain = (
            sum(torch.sigmoid(self.gain(drop(feature))).squeeze(-1) for drop in self.dropouts) / n
        )
        return classes, ordinal, gain


def session_titles(table: pd.DataFrame) -> dict[int, str]:
    """Tiêu đề bài liền trước và liền sau (id cách không quá 4) trong cùng (venue, year), không dùng nhãn."""
    out = {}
    research = table[table["is_proceedings"] == 0].sort_values(["venue", "year", "id"])
    for _, block in research.groupby(["venue", "year"]):
        ids, titles = block["id"].tolist(), block["title_clean"].tolist()
        for i, paper_id in enumerate(ids):
            near = [j for j in (i - 1, i + 1) if 0 <= j < len(ids) and abs(ids[j] - paper_id) <= 4]
            out[paper_id] = " | ".join(titles[j][:95] for j in near)
    return out


def input_texts(table: pd.DataFrame, spec: FineTune) -> list[str]:
    prefix = "passage: " if "e5-" in spec.encoder else ""
    sessions = session_titles(table)
    texts = []
    for r in table.itertuples():
        flags = " ".join(name for column, name in FLAG_NAMES.items() if getattr(r, column))
        flags = f" [{flags}]" if flags else ""
        parts = [f"{prefix}Venue: {r.venue.upper()} {r.year}{flags}.", f"Title: {r.title_clean}"]
        authors = f"Authors: {r.authors_text[:200]}." if r.authors_text else ""
        session = sessions.get(r.id, "")
        if spec.text == "title":
            parts.append(authors)
        elif spec.text == "context":
            parts.append(f"Topics: {r.topics[:160]}." if r.topics else "")
            parts.append(f"Summary: {r.abstract[:360]}" if r.abstract else "")
            parts.append(f"Session: {session}" if session else "")
        else:
            parts.append(authors)
            parts.append(f"Topics: {r.topics[:200]}." if r.topics else "")
            parts.append(f"Abstract: {r.abstract[:1200]}" if r.abstract else "")
        texts.append(" ".join(p for p in parts if p))
    return texts


def fit_encoder(
    spec: FineTune, data: TensorDataset, device: torch.device, epochs: int
) -> MultiTaskEncoder:
    loader = DataLoader(data, batch_size=spec.batch, shuffle=True)
    model = MultiTaskEncoder(spec.encoder).to(device)
    encoder_params = list(model.backbone.parameters())
    head_params = [p for name, p in model.named_parameters() if not name.startswith("backbone.")]
    groups = [{"params": encoder_params, "lr": spec.lr}, {"params": head_params, "lr": LR_HEAD}]
    optimizer = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    steps = -(-len(loader) // spec.accumulate) * epochs
    schedule = get_cosine_schedule_with_warmup(optimizer, int(WARMUP * steps), steps)
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        for step, batch in enumerate(loader, start=1):
            *inputs, label = (t.to(device) for t in batch)
            (multitask_loss(model(*inputs), label) / spec.accumulate).backward()
            if step % spec.accumulate == 0 or step == len(loader):
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                schedule.step()
    return model.eval()


@torch.no_grad()
def predict(
    model: MultiTaskEncoder, data: TensorDataset, batch: int, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    parts = [
        combine_heads(model(*(t.to(device) for t in inputs)))
        for inputs in DataLoader(data, batch_size=batch)
    ]
    gain, worth = zip(*parts, strict=True)
    return np.concatenate(gain), np.concatenate(worth)


def cross_validate(
    papers: Papers, spec: FineTune, device: torch.device, epochs: int = EPOCHS
) -> tuple[np.ndarray, np.ndarray]:
    """(gain, worthwhile) của mọi bài: OOF ở hàng train, trung bình 5 mô hình fold ở hàng test."""
    tokenizer = AutoTokenizer.from_pretrained(spec.encoder)
    texts, n_train = input_texts(papers.table, spec), papers.n_train
    parts = [  # đệm riêng train và test: độ dài lô ảnh hưởng số thực ở chữ số cuối
        tokenizer(
            part, padding=True, truncation=True, max_length=spec.max_length, return_tensors="pt"
        )
        for part in (texts[:n_train], texts[n_train:])
    ]
    keys = ("input_ids", "attention_mask", "token_type_ids")
    train, test = ([tokens[key] for key in keys] for tokens in parts)
    label = torch.from_numpy(papers.label).long()
    gain, worth = np.zeros(len(texts)), np.zeros(len(texts))
    for k, (fit, held_out) in enumerate(papers.fold_rows()):
        set_seed(SEED + k)
        data = TensorDataset(*(t[fit] for t in train), label[fit])
        model = fit_encoder(spec, data, device, epochs)
        evaluations = (
            (held_out, [t[held_out] for t in train], 1),
            (papers.test_rows, test, 5),
        )
        for rows, inputs, share in evaluations:
            g, w = predict(model, TensorDataset(*inputs), 2 * spec.batch, device)
            gain[rows] += g / share
            worth[rows] += w / share
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
        print(f"fold {k} done", flush=True)
    return gain, worth


def main() -> None:
    name = sys.argv[1]
    papers = load_papers(enriched=True)
    gain, worth = cross_validate(papers, MODELS[name], pick_device())
    save_predictions(f"ft_{name}", papers.n_train, gain, worth)


if __name__ == "__main__":
    main()
