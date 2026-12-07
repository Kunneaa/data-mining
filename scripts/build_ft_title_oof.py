"""Cache dự đoán của encoder tiêu đề fine-tune TRONG TỪNG FOLD cho khối tuỳ chọn PAPER_PRIORITY_FT_BLOCK.

torch và transformers KHÔNG thuộc dependency của project: chạy trong môi trường uv tạm, mỗi seed một lần
  PAPER_PRIORITY_SEED=42 uv run --with torch --with sentence-transformers python scripts/build_ft_title_oof.py
R42: chép title_emb_e5_large_t.npz vào thư mục cache riêng và thêm --retrieval-conditioned vào lệnh trên.
R56: --model e5_large đổi backbone sang e5-large-v2 (mean pooling, tiền tố "query: ", LR encoder 2e-5); mặc định
bge_small giữ đúng công thức của F. K1 và R42 chỉ chạy với bge_small.
N59 (holdout dự trữ): --model bge_base / deberta_v3_base dựng lại cache F2 (bge-base) và V3 (DeBERTa-v3-base)
theo đúng công thức đã lưu trong metadata của chúng ([CLS], không tiền tố, LR encoder 5e-5); DeBERTa cần thêm
--with sentencepiece --with protobuf.
R58: --tapt-dir DIR tiếp tục tiền huấn luyện MLM BGE-small trên tiêu đề (không nhãn) rồi chạy công thức F.
N60: thêm --tapt-corpus FILE (corpus.txt của scripts/fetch_dblp_titles.py) là DAPT: MLM trên tiêu đề corpus +
train + test, DAPT_EPOCHS epoch (scripts/ft_tapt.py), khoá cache bge_small_ft_dapt.
Dựng lại đúng các fold 3x5 của pipeline (training/stacking.py: RepeatedStratifiedKFold, seed pipeline, tầng
venue + nhãn). Mỗi fold: chia hàng tham chiếu thành 5 phần theo nhãn, fine-tune 5 mô hình (mỗi mô hình học
4 phần, dừng sớm theo BCE trên phần còn lại), dự đoán hàng đánh giá và hàng test bằng TB xác suất của 5 mô
hình. Nhãn của hàng đánh giá không tham gia fit hay dừng sớm; script không chấm gì trên hàng đánh giá.
Ghi artifacts/title_ft_<key>_s<seed>.npz: ids, pred (lần lặp, hàng, 4) = P(y > k) với k = 1..4 (hàng train:
dự đoán của fold giữ nó lại; hàng test: TB 5 fold của lần lặp), fold (lần lặp, hàng; -1 ở hàng test).
Pipeline kiểm fold của từng hàng trước khi dùng (training/finetuned_block.py). Kết quả từng fold lưu tạm
trong <cache>.parts/ để chạy tiếp khi bị ngắt. Fine-tune trên MPS không tái lập từng bit: cache là tham chiếu,
script không dựng đè lên cache đã có. Kiểm rò rỉ nhãn: scripts/check_ft_title_oof.py.
"""

import argparse
import hashlib
import json
import shutil
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from fetch_dblp_titles import dapt_titles
from ft_references import REF_COUNT, fold_references, reference_order, title_groups
from ft_tapt import DAPT_EPOCHS, TAPT_EPOCHS, TAPT_PARAMS, adapt, weights_sha256
from huggingface_hub import snapshot_download
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from transformers import AutoConfig, AutoModel, AutoTokenizer

from paper_priority.modules.preprocessing import load_and_clean_data
from paper_priority.modules.training import early_paper_weights
from paper_priority.shared.config import ARTIFACTS_DIR, DATA_DIR, SEED

KEY, MODEL = "bge_small_ft", "BAAI/bge-small-en-v1.5"
KNN_KEY = "bge_small_ft_knn"
RETRIEVAL_KEY = "bge_small_ft_ref4"
TAPT_KEY = "bge_small_ft_tapt"  # R58: BGE-small sau TAPT trên tiêu đề (scripts/ft_tapt.py)
DAPT_KEY = (
    "bge_small_ft_dapt"  # N60: như TAPT, thêm corpus tiêu đề DBLP (scripts/fetch_dblp_titles.py)
)
RETRIEVAL_MAX_LEN = 96
KNN_NEIGHBORS, KNN_TEMPERATURE = 20, 0.1
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
N_SPLITS, N_REPEATS, N_INNER = 5, 3, 5  # fold ngoài như pipeline; 5 mô hình trong mỗi fold
N_THRESHOLDS = 4  # P(y > 1) .. P(y > 4)
MAX_LEN, BATCH, MAX_EPOCHS, PATIENCE = 64, 32, 8, 2
LR_ENCODER, LR_HEAD, WEIGHT_DECAY, WARMUP, CLIP, DROPOUT = 5e-5, 1e-3, 0.01, 0.06, 1.0, 0.1
PARAMS = {
    "n_inner": N_INNER,
    "max_len": MAX_LEN,
    "batch": BATCH,
    "max_epochs": MAX_EPOCHS,
    "patience": PATIENCE,
    "lr_encoder": LR_ENCODER,
    "lr_head": LR_HEAD,
    "weight_decay": WEIGHT_DECAY,
    "warmup": WARMUP,
    "clip": CLIP,
    "dropout": DROPOUT,
}


# chỉ tải phần transformers cần (repo e5 còn có onnx, openvino, pytorch_model.bin: vài GB không dùng)
SNAPSHOT_FILES = ("*.json", "*.txt", "model.safetensors")


@dataclass(frozen=True)
class Backbone:
    """Encoder được fine-tune: khoá cache, checkpoint HF ghim revision, pooling, tiền tố tiêu đề, LR encoder."""

    key: str
    model: str
    revision: str
    pool: str  # "cls" hoặc "mean" (TB có mặt nạ attention)
    prefix: str
    lr_encoder: float
    files: tuple[str, ...] = SNAPSHOT_FILES  # mẫu file của snapshot cần tải


BACKBONES = {
    "bge_small": Backbone(KEY, MODEL, REVISION, "cls", "", LR_ENCODER),
    # R56: cùng snapshot với khối đóng băng e5_large_t (featurize/extra_embeddings.py)
    "e5_large": Backbone(
        "e5_large_ft",
        "intfloat/e5-large-v2",
        "f169b11e22de13617baa190a028a32f3493550b6",
        "mean",
        "query: ",
        2e-5,
    ),
    # công thức của cache F2 / V3 (metadata model, revision, params của chúng): [CLS], không tiền tố
    "bge_base": Backbone(
        "bge_base_ft",
        "BAAI/bge-base-en-v1.5",
        "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
        "cls",
        "",
        5e-5,
    ),
    # revision này chỉ có pytorch_model.bin và tokenizer sentencepiece (spm.model)
    "deberta_v3_base": Backbone(
        "deberta_v3_base_ft",
        "microsoft/deberta-v3-base",
        "8ccc9b6f36199bec6961081d44eb72fb3f7353f3",
        "cls",
        "",
        5e-5,
        ("*.json", "spm.model", "pytorch_model.bin"),
    ),
}


def download(backbone: Backbone) -> str:
    """Thư mục snapshot HF của `backbone` ở đúng revision ghim."""
    return snapshot_download(
        backbone.model, revision=backbone.revision, allow_patterns=list(backbone.files)
    )


def _cpu_copy(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Bản sao trọng số trên CPU (giá trị y hệt; `load_state_dict` chép lại về thiết bị của mô hình)."""
    return {k: v.detach().to("cpu", copy=True) for k, v in module.state_dict().items()}


class TitleOrdinalModel:
    """Encoder + đầu ra tuyến tính 4 ngưỡng trên vector gộp của backbone; `fit` bắt đầu lại từ trọng số pretrained."""

    def __init__(
        self,
        snapshot: str,
        titles: list[str],
        labels: np.ndarray,
        weights: np.ndarray,
        device: str,
        backbone: Backbone = BACKBONES["bge_small"],
    ) -> None:
        self.device, self.titles, self.labels, self.backbone = device, titles, labels, backbone
        self.tok = AutoTokenizer.from_pretrained(snapshot)
        # chỉ họ BERT có tầng pooler (không dùng) để bỏ; DeBERTa không nhận tham số này
        no_pooler = AutoConfig.from_pretrained(snapshot).model_type == "bert"
        extra = {"add_pooling_layer": False} if no_pooler else {}
        # float32 như bản V3 gốc: transformers 5 nạp theo dtype của config (DeBERTa-v3 ghi float16)
        self.enc = AutoModel.from_pretrained(snapshot, dtype=torch.float32, **extra).to(device)
        self.init_state = _cpu_copy(self.enc)
        self.head = torch.nn.Linear(self.enc.config.hidden_size, N_THRESHOLDS).to(device)
        self.drop = torch.nn.Dropout(DROPOUT)
        # nhãn NaN (hàng test) cho mục tiêu 0 và không bao giờ được đưa vào fit
        targets = labels[:, None] > np.arange(1, N_THRESHOLDS + 1)
        self.targets = torch.tensor(targets, dtype=torch.float32, device=device)
        self.weights = torch.tensor(weights, dtype=torch.float32, device=device)
        self.training_multiplier: torch.Tensor | None = None

    def _logits(self, rows: np.ndarray) -> torch.Tensor:
        batch = self.tok(
            [self.backbone.prefix + self.titles[i] for i in rows],
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        ).to(self.device)
        hidden = self.enc(**batch).last_hidden_state
        if self.backbone.pool == "cls":
            pooled = hidden[:, 0]
        else:
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return self.head(self.drop(pooled))

    def _weighted_bce(self, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """(tổng BCE có trọng số, tổng trọng số) của lô `rows`; BCE mỗi hàng là TB 4 ngưỡng."""
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            self._logits(rows), self.targets[rows], reduction="none"
        )
        if self.enc.training and self.training_multiplier is not None:
            loss = loss * self.training_multiplier[rows]
        w = self.weights[rows]
        return (loss.mean(dim=1) * w).sum(), w.sum()

    def _set_mode(self, train: bool) -> None:
        self.enc.train(train)
        self.drop.train(train)

    @torch.no_grad()
    def loss(self, rows: np.ndarray) -> float:
        """BCE trung bình có trọng số trên `rows` (chế độ eval)."""
        self._set_mode(False)
        parts = [self._weighted_bce(rows[i : i + 256]) for i in range(0, len(rows), 256)]
        return float(sum(p[0] for p in parts) / sum(p[1] for p in parts))

    @torch.no_grad()
    def predict(self, rows: np.ndarray) -> np.ndarray:
        """(len(rows), 4) xác suất P(y > k)."""
        self._set_mode(False)
        out = [self._probabilities(rows[i : i + 256]) for i in range(0, len(rows), 256)]
        return torch.cat(out).float().cpu().numpy()

    def _probabilities(self, rows: np.ndarray) -> torch.Tensor:
        return torch.sigmoid(self._logits(rows))

    def fit(self, train: np.ndarray, val: np.ndarray, seed: int) -> tuple[int, float]:
        """Fine-tune trên `train`, giữ trọng số của epoch có BCE thấp nhất trên `val`; trả (epoch, BCE)."""
        torch.manual_seed(seed)
        self.enc.load_state_dict(self.init_state)
        self.head.reset_parameters()
        opt = torch.optim.AdamW(
            [
                {"params": self.enc.parameters(), "lr": self.backbone.lr_encoder},
                {"params": self.head.parameters(), "lr": LR_HEAD},
            ],
            weight_decay=WEIGHT_DECAY,
        )
        total = MAX_EPOCHS * int(np.ceil(len(train) / BATCH))
        warm = max(1, int(WARMUP * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / (total - warm)))
        )
        rng = np.random.default_rng(seed)
        best_loss, best_epoch, best_state, bad = np.inf, 0, None, 0
        for epoch in range(1, MAX_EPOCHS + 1):
            self._set_mode(True)
            order = rng.permutation(train)
            for i in range(0, len(order), BATCH):
                num, den = self._weighted_bce(order[i : i + BATCH])
                opt.zero_grad()
                (num / den).backward()
                torch.nn.utils.clip_grad_norm_(
                    [*self.enc.parameters(), *self.head.parameters()], CLIP
                )
                opt.step()
                sched.step()
            val_loss = self.loss(val)
            if val_loss < best_loss:
                best_loss, best_epoch, bad = val_loss, epoch, 0
                best_state = (_cpu_copy(self.enc), _cpu_copy(self.head))
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        self.enc.load_state_dict(best_state[0])
        self.head.load_state_dict(best_state[1])
        del opt, sched, best_state
        if self.device == "mps":  # trả bộ nhớ đệm MPS giữa các lần fit (e5-large, R56)
            torch.mps.empty_cache()
        return best_epoch, best_loss


def knn_ordinal_weights(embeddings: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Weight each training target by leave-one-out neighbor confidence in its true class."""
    if len(labels) < 2:
        raise ValueError("k-NN calibration requires at least two training rows")
    unit = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, -np.inf)
    count = min(KNN_NEIGHBORS, len(labels) - 1)
    neighbors = np.argsort(-similarity, axis=1, stable=True)[:, :count]
    nearest = np.take_along_axis(similarity, neighbors, axis=1)
    weights = np.exp((nearest - nearest[:, :1]) / KNN_TEMPERATURE)
    weights /= weights.sum(axis=1, keepdims=True)
    targets = labels[:, None] > np.arange(1, N_THRESHOLDS + 1)
    agrees = targets[neighbors] == targets[:, None, :]
    confidence = (weights[:, :, None] * agrees).sum(axis=1)
    return 1.0 + (1.0 - confidence) ** 2


class KnnTitleOrdinalModel(TitleOrdinalModel):
    """The K1 variant changes training BCE while keeping early stopping on the original BCE."""

    embeddings: np.ndarray

    def fit(self, train: np.ndarray, val: np.ndarray, seed: int) -> tuple[int, float]:
        multiplier = np.ones((len(self.labels), N_THRESHOLDS), dtype=np.float32)
        multiplier[train] = knn_ordinal_weights(self.embeddings[train], self.labels[train])
        self.training_multiplier = torch.as_tensor(multiplier, device=self.device)
        try:
            return super().fit(train, val, seed)
        finally:
            self.training_multiplier = None


class RetrievalTitleOrdinalModel(TitleOrdinalModel):
    """R42: predict the query label given a retrieved, rated title from child training."""

    def set_retrieval(self, embeddings: np.ndarray) -> None:
        self._reference_order = reference_order(embeddings)
        self._title_groups = title_groups(self.titles)

    def fit(self, train: np.ndarray, val: np.ndarray, seed: int) -> tuple[int, float]:
        self._references = fold_references(self._reference_order, self._title_groups, train)
        self._rated_titles = {i: f"(rating: {int(self.labels[i])}) {self.titles[i]}" for i in train}
        self._reference_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        return super().fit(train, val, seed)

    def _pair_logits(self, rows: np.ndarray, references: np.ndarray) -> torch.Tensor:
        batch = self.tok(
            [self.titles[i] for i in rows],
            [self._rated_titles[i] for i in references],
            padding=True,
            truncation=True,
            max_length=RETRIEVAL_MAX_LEN,
            return_tensors="pt",
        ).to(self.device)
        return self.head(self.drop(self.enc(**batch).last_hidden_state[:, 0]))

    def _logits(self, rows: np.ndarray) -> torch.Tensor:
        draw = self._reference_rng.integers(REF_COUNT, size=len(rows))
        return self._pair_logits(rows, self._references[rows, draw])

    def _probabilities(self, rows: np.ndarray) -> torch.Tensor:
        return torch.stack(
            [torch.sigmoid(self._pair_logits(rows, refs)) for refs in self._references[rows].T]
        ).mean(dim=0)

    def _weighted_bce(self, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        if self.enc.training:
            return super()._weighted_bce(rows)
        loss = torch.nn.functional.binary_cross_entropy(
            self._probabilities(rows), self.targets[rows], reduction="none"
        )
        w = self.weights[rows]
        return (loss.mean(dim=1) * w).sum(), w.sum()


def fold_predictions(
    model: TitleOrdinalModel, ref: np.ndarray, eval_sets: list[np.ndarray], seed: int
) -> list[np.ndarray]:
    """TB xác suất của N_INNER mô hình fit trong `ref` (mỗi mô hình dừng sớm trên phần `ref` nó không học)."""
    inner = StratifiedKFold(N_INNER, shuffle=True, random_state=seed)
    out = [np.zeros((len(ev), N_THRESHOLDS)) for ev in eval_sets]
    for k, (tr, va) in enumerate(inner.split(ref, model.labels[ref].astype(int))):
        t0 = time.time()
        epoch, val_loss = model.fit(ref[tr], ref[va], seed=seed * 10 + k)
        for m, ev in enumerate(eval_sets):
            out[m] += model.predict(ev) / N_INNER
        print(
            f"    inner {k}: best epoch {epoch}, inner-val BCE {val_loss:.4f}, {time.time() - t0:.0f}s",
            flush=True,
        )
    return out


def build_model(
    device: str,
    use_knn: bool,
    *,
    use_retrieval: bool = False,
    backbone: Backbone = BACKBONES["bge_small"],
    tapt_dir: Path | None = None,
    tapt_corpus: Path | None = None,
) -> tuple[TitleOrdinalModel, pd.DataFrame]:
    if (use_knn or use_retrieval or tapt_dir) and backbone.key != KEY:
        raise ValueError("K1, R42 and TAPT use the BGE-small backbone ([CLS], no prefix) only")
    if tapt_dir and (use_knn or use_retrieval):
        raise ValueError("TAPT is not combined with K1 or R42")
    d = Path(DATA_DIR)
    full, _ = load_and_clean_data(
        str(d / "train.csv"), str(d / "Test.csv"), str(d / "Submission.csv")
    )
    ids = full["id"].to_numpy()
    snapshot = download(backbone)
    if tapt_dir:  # không nhãn: toàn bộ tiêu đề train + test (DAPT: thêm corpus trước chúng)
        titles, epochs, corpus_sha = full["clean_title"].tolist(), TAPT_EPOCHS, None
        if tapt_corpus:
            titles, info = dapt_titles(tapt_corpus, titles)
            epochs, corpus_sha = DAPT_EPOCHS, info["sha256"]
        snapshot = str(adapt(snapshot, titles, tapt_dir, device, epochs, corpus_sha))
    model_class = TitleOrdinalModel
    if use_knn:
        model_class = KnnTitleOrdinalModel
    if use_retrieval:
        model_class = RetrievalTitleOrdinalModel
    model = model_class(
        snapshot,
        full["clean_title"].tolist(),
        full["Label"].to_numpy(dtype=float),
        early_paper_weights(ids),
        device,
        backbone,
    )
    if isinstance(model, (KnnTitleOrdinalModel, RetrievalTitleOrdinalModel)):
        path = Path(ARTIFACTS_DIR) / "title_emb_e5_large_t.npz"
        with np.load(path) as cache:
            if not np.array_equal(cache["ids"], ids):
                raise ValueError(f"{path} was built for other rows (ids differ)")
            embeddings = cache["emb"].astype(np.float32)
        if isinstance(model, KnnTitleOrdinalModel):
            model.embeddings = embeddings
        else:
            model.set_retrieval(embeddings)
    return model, full


def training_folds(
    full: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, Iterator[tuple[np.ndarray, np.ndarray]]]:
    """The same ordered fold indices as the submission pipeline."""
    train_idx = np.where(full["is_test"] == 0)[0]
    test_idx = np.where(full["is_test"] == 1)[0]
    # đúng cách chia của training/stacking.py::_run_repeats
    strat_key = (
        full.loc[train_idx, "venue"] + "_" + full.loc[train_idx, "Label"].astype(int).astype(str)
    )
    folds = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
    ).split(train_idx, strat_key)
    return train_idx, test_idx, folds


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument(
        "--knn-calibrated", dest="key", action="store_const", const=KNN_KEY, help="train K1"
    )
    modes.add_argument(
        "--retrieval-conditioned",
        dest="key",
        action="store_const",
        const=RETRIEVAL_KEY,
        help="train R42 with four rated reference titles",
    )
    ap.add_argument(
        "--model", choices=sorted(BACKBONES), default="bge_small", help="backbone (R56: e5_large)"
    )
    ap.add_argument(
        "--tapt-dir",
        type=Path,
        help="R58: TAPT the encoder into this directory (reused if present)",
    )
    ap.add_argument(
        "--tapt-corpus",
        type=Path,
        help="N60: DAPT, i.e. also MLM on these titles (corpus.txt); needs --tapt-dir",
    )
    args = ap.parse_args()
    if args.tapt_corpus is not None and args.tapt_dir is None:
        ap.error("--tapt-corpus needs --tapt-dir")
    if args.tapt_dir is not None:
        if args.key is not None or args.model != "bge_small":
            ap.error("--tapt-dir needs --model bge_small and no other mode")
        args.key = DAPT_KEY if args.tapt_corpus is not None else TAPT_KEY
    elif args.key is None:
        args.key = BACKBONES[args.model].key
    elif args.model != "bge_small":
        ap.error("--knn-calibrated and --retrieval-conditioned need --model bge_small")
    return args


def cache_params(key: str) -> dict:
    params = PARAMS | {"knn_calibrated": key == KNN_KEY}
    backbone = next((b for b in BACKBONES.values() if b.key == key), None)
    if backbone is not None and backbone.key != KEY:
        params |= {
            "lr_encoder": backbone.lr_encoder,
            "pool": backbone.pool,
            "prefix": backbone.prefix,
        }
    if key == TAPT_KEY:
        params |= {"tapt": TAPT_PARAMS}
    if key == DAPT_KEY:
        params |= {"tapt": TAPT_PARAMS | {"epochs": DAPT_EPOCHS}}
    if key == RETRIEVAL_KEY:
        params |= {
            "retrieval_conditioned": True,
            "max_len": RETRIEVAL_MAX_LEN,
            "n_references": REF_COUNT,
        }
    return params


def main() -> None:
    args = parse_args()
    key = args.key
    out = Path(ARTIFACTS_DIR) / f"title_ft_{key}_s{SEED}.npz"
    if out.exists():
        raise SystemExit(f"{out} already exists; use a separate output directory to rebuild")

    backbone = BACKBONES[args.model]
    model, full = build_model(
        args.device,
        key == KNN_KEY,
        use_retrieval=key == RETRIEVAL_KEY,
        backbone=backbone,
        tapt_dir=args.tapt_dir,
        tapt_corpus=args.tapt_corpus,
    )
    ids = full["id"].to_numpy()
    train_idx, test_idx, folds = training_folds(full)
    targets = np.column_stack((ids[train_idx], model.labels[train_idx])).astype("<i8")
    target_hash = hashlib.sha256(targets.tobytes()).hexdigest()
    params = cache_params(key)
    part_hash = target_hash  # khoá của các part theo fold; với TAPT gắn thêm trọng số encoder
    if args.tapt_dir:
        tapt_sha = weights_sha256(args.tapt_dir)
        params["tapt"] = params["tapt"] | {"weights_sha256": tapt_sha}
        if args.tapt_corpus:
            params["dapt_corpus"] = dapt_titles(args.tapt_corpus, full["clean_title"].tolist())[1]
        part_hash = hashlib.sha256(f"{target_hash}:{tapt_sha}".encode()).hexdigest()

    parts = out.with_suffix(".parts")
    parts.mkdir(parents=True, exist_ok=True)
    pred = np.zeros((N_REPEATS, len(full), N_THRESHOLDS), dtype=np.float32)
    fold_of = np.full((N_REPEATS, len(full)), -1, dtype=np.int8)
    t_start = time.time()
    for j, (tr_i, va_i) in enumerate(folds):
        rep, fi = divmod(j, N_SPLITS)
        ref, ev = train_idx[tr_i], train_idx[va_i]
        part = parts / f"r{rep}f{fi}.npz"
        if not part.exists():
            print(f"seed {SEED} repeat {rep} fold {fi} ({time.time() - t_start:.0f}s)", flush=True)
            p_ev, p_test = fold_predictions(model, ref, [ev, test_idx], seed=SEED * 1000 + j)
            pending = part.with_suffix(".tmp.npz")
            np.savez(
                pending,
                target_hash=part_hash,
                ev_ids=ids[ev],
                test_ids=ids[test_idx],
                ev=p_ev,
                test=p_test,
            )
            pending.replace(part)
        with np.load(part) as saved:
            target_matches = "target_hash" in saved and saved["target_hash"].item() == part_hash
            if not target_matches or not (
                np.array_equal(saved["ev_ids"], ids[ev])
                and np.array_equal(saved["test_ids"], ids[test_idx])
            ):
                raise SystemExit(f"{part} was built for other data; use a fresh output directory")
            pred[rep, ev] = saved["ev"]
            pred[rep, test_idx] += saved["test"] / N_SPLITS
        fold_of[rep, ev] = fi
    with NamedTemporaryFile(dir=out.parent) as temporary:
        np.savez_compressed(
            temporary,
            ids=ids,
            pred=pred,
            fold=fold_of,
            key=np.array(key),
            model=np.array(backbone.model),
            revision=np.array(backbone.revision),
            train_target_sha256=np.array(target_hash),
            params=np.array(json.dumps(params)),
        )
        temporary.flush()
        out.hardlink_to(temporary.name)
    shutil.rmtree(parts)
    print(
        f"{out}: pred {pred.shape} from {backbone.model}@{backbone.revision[:8]} on {args.device}"
    )


if __name__ == "__main__":
    main()
