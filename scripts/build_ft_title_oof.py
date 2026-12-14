"""Cache dự đoán của encoder tiêu đề fine-tune TRONG TỪNG FOLD cho khối tuỳ chọn PAPER_PRIORITY_FT_BLOCK.

torch và transformers KHÔNG thuộc dependency của project: chạy trong môi trường uv tạm, mỗi seed một lần
  PAPER_PRIORITY_SEED=42 uv run --with torch --with sentence-transformers python scripts/build_ft_title_oof.py
--model chọn bge_small, bge_base, deberta_v3_base, specter2 hoặc scibert. DeBERTa cần
--with sentencepiece --with protobuf. AVG3 dùng ba cache đầu, AVG5S dùng cả năm.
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
from huggingface_hub import snapshot_download
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from transformers import AutoConfig, AutoModel, AutoTokenizer

from paper_priority.modules.preprocessing import load_competition_data
from paper_priority.modules.training import early_paper_weights
from paper_priority.shared.config import ARTIFACTS_DIR, DATA_DIR, SEED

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
SNAPSHOT_FILES = ("*.json", "*.txt", "model.safetensors")


@dataclass(frozen=True)
class Backbone:
    """Encoder được fine-tune: khoá cache, checkpoint HF ghim revision, mẫu file cần tải của snapshot."""

    key: str
    model: str
    revision: str
    files: tuple[str, ...] = SNAPSHOT_FILES


BACKBONES = {
    "bge_small": Backbone(
        "bge_small_ft", "BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    ),
    "bge_base": Backbone(
        "bge_base_ft", "BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
    ),
    # revision này chỉ có pytorch_model.bin và tokenizer sentencepiece (spm.model)
    "deberta_v3_base": Backbone(
        "deberta_v3_base_ft",
        "microsoft/deberta-v3-base",
        "8ccc9b6f36199bec6961081d44eb72fb3f7353f3",
        ("*.json", "spm.model", "pytorch_model.bin"),
    ),
    # hai encoder khoa học (Package V2 dùng trước); revision này chỉ có pytorch_model.bin
    "specter2": Backbone(
        "specter2_ft",
        "allenai/specter2_base",
        "3447645e1def9117997203454fa4495937bfbd83",
        ("*.json", "*.txt", "pytorch_model.bin"),
    ),
    "scibert": Backbone(
        "scibert_ft",
        "allenai/scibert_scivocab_uncased",
        "24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1",
        ("*.json", "*.txt", "pytorch_model.bin"),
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
    """Encoder + đầu ra tuyến tính 4 ngưỡng trên vector [CLS]; `fit` bắt đầu lại từ trọng số pretrained."""

    def __init__(
        self,
        snapshot: str,
        titles: list[str],
        labels: np.ndarray,
        weights: np.ndarray,
        device: str,
    ) -> None:
        self.device, self.titles, self.labels = device, titles, labels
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

    def _logits(self, rows: np.ndarray) -> torch.Tensor:
        batch = self.tok(
            [self.titles[i] for i in rows],
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        ).to(self.device)
        return self.head(self.drop(self.enc(**batch).last_hidden_state[:, 0]))

    def _weighted_bce(self, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """(tổng BCE có trọng số, tổng trọng số) của lô `rows`; BCE mỗi hàng là TB 4 ngưỡng."""
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            self._logits(rows), self.targets[rows], reduction="none"
        )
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
        out = [torch.sigmoid(self._logits(rows[i : i + 256])) for i in range(0, len(rows), 256)]
        return torch.cat(out).float().cpu().numpy()

    def fit(self, train: np.ndarray, val: np.ndarray, seed: int) -> tuple[int, float]:
        """Fine-tune trên `train`, giữ trọng số của epoch có BCE thấp nhất trên `val`; trả (epoch, BCE)."""
        torch.manual_seed(seed)
        self.enc.load_state_dict(self.init_state)
        self.head.reset_parameters()
        opt = torch.optim.AdamW(
            [
                {"params": self.enc.parameters(), "lr": LR_ENCODER},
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
        if self.device == "mps":  # trả bộ nhớ đệm MPS giữa các lần fit
            torch.mps.empty_cache()
        return best_epoch, best_loss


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


def build_model(device: str, backbone: Backbone) -> tuple[TitleOrdinalModel, pd.DataFrame]:
    full, _ = load_competition_data(DATA_DIR)
    model = TitleOrdinalModel(
        download(backbone),
        full["clean_title"].tolist(),
        full["Label"].to_numpy(dtype=float),
        early_paper_weights(full["id"].to_numpy()),
        device,
    )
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--model", choices=sorted(BACKBONES), default="bge_small")
    args = ap.parse_args()
    backbone = BACKBONES[args.model]
    out = Path(ARTIFACTS_DIR) / f"title_ft_{backbone.key}_s{SEED}.npz"
    if out.exists():
        raise SystemExit(f"{out} already exists; use a separate output directory to rebuild")

    model, full = build_model(args.device, backbone)
    ids = full["id"].to_numpy()
    train_idx, test_idx, folds = training_folds(full)
    targets = np.column_stack((ids[train_idx], model.labels[train_idx])).astype("<i8")
    target_hash = hashlib.sha256(targets.tobytes()).hexdigest()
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
                target_hash=target_hash,
                ev_ids=ids[ev],
                test_ids=ids[test_idx],
                ev=p_ev,
                test=p_test,
            )
            pending.replace(part)
        with np.load(part) as saved:
            target_matches = "target_hash" in saved and saved["target_hash"].item() == target_hash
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
            key=np.array(backbone.key),
            model=np.array(backbone.model),
            revision=np.array(backbone.revision),
            train_target_sha256=np.array(target_hash),
            params=np.array(json.dumps(PARAMS)),
        )
        temporary.flush()
        out.hardlink_to(temporary.name)
    shutil.rmtree(parts)
    print(
        f"{out}: pred {pred.shape} from {backbone.model}@{backbone.revision[:8]} on {args.device}"
    )


if __name__ == "__main__":
    main()
