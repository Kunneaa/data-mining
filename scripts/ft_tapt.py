"""TAPT (Gururangan et al., 2020): tiếp tục tiền huấn luyện MLM của encoder trên tiêu đề, KHÔNG dùng nhãn.

Dùng cho `build_ft_title_oof.py --tapt-dir DIR` (R58): chạy một lần trên toàn bộ tiêu đề train + test
(đầu vào không nhãn, như TF-IDF và embedding của pipeline; Rules §7), lưu encoder đã thích nghi vào DIR,
rồi công thức F fine-tune từ DIR thay cho checkpoint gốc. Nhãn và fold không tham gia bước này.
DAPT (N60, `--tapt-corpus`): cùng tham số MLM, thêm corpus tiêu đề DBLP (scripts/fetch_dblp_titles.py) và
DAPT_EPOCHS = 10 (corpus lớn hơn ~10 lần; tổng bước tương đương TAPT), ghi trước ở Log vault 04/12.
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling

TAPT_EPOCHS, TAPT_BATCH, TAPT_LR, TAPT_WARMUP, TAPT_MASK = 100, 32, 1e-4, 0.06, 0.15
TAPT_MAX_LEN, TAPT_WEIGHT_DECAY, TAPT_SEED = 64, 0.01, 0
DAPT_EPOCHS = 10
TAPT_PARAMS = {
    "epochs": TAPT_EPOCHS,
    "batch": TAPT_BATCH,
    "lr": TAPT_LR,
    "warmup": TAPT_WARMUP,
    "mask_prob": TAPT_MASK,
    "max_len": TAPT_MAX_LEN,
    "weight_decay": TAPT_WEIGHT_DECAY,
    "seed": TAPT_SEED,
}


def adapt(
    snapshot: str,
    titles: list[str],
    out_dir: Path,
    device: str,
    epochs: int = TAPT_EPOCHS,
    corpus_sha256: str | None = None,
) -> Path:
    """Encoder của `snapshot` sau `epochs` epoch MLM trên `titles`, lưu ở `out_dir` (dùng lại nếu đã có).

    DAPT truyền `corpus_sha256` để thư mục chỉ được dùng lại với đúng corpus đó; TAPT không ghi khoá này.
    """
    params = TAPT_PARAMS | {"epochs": epochs}
    corpus = {} if corpus_sha256 is None else {"corpus_sha256": corpus_sha256}
    done = out_dir / "tapt.json"
    if done.exists():
        saved = json.loads(done.read_text())
        expected = {"source": snapshot, "n_titles": len(titles), "params": params} | corpus
        if any(saved.get(k) != v for k, v in expected.items()):
            raise SystemExit(f"{out_dir} was adapted with other settings; use a fresh directory")
        return out_dir
    torch.manual_seed(TAPT_SEED)
    tok = AutoTokenizer.from_pretrained(snapshot)
    mlm = AutoModelForMaskedLM.from_pretrained(snapshot).to(device)
    enc = tok(titles, truncation=True, max_length=TAPT_MAX_LEN)
    examples = [{"input_ids": ids} for ids in enc["input_ids"]]
    collate = DataCollatorForLanguageModeling(tok, mlm_probability=TAPT_MASK)
    opt = torch.optim.AdamW(mlm.parameters(), lr=TAPT_LR, weight_decay=TAPT_WEIGHT_DECAY)
    steps = epochs * int(np.ceil(len(examples) / TAPT_BATCH))
    warm = max(1, int(TAPT_WARMUP * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm)))
    )
    rng = np.random.default_rng(TAPT_SEED)
    mlm.train()
    t0, losses = time.time(), []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(examples))
        total = 0.0
        for i in range(0, len(order), TAPT_BATCH):
            batch = collate([examples[j] for j in order[i : i + TAPT_BATCH]]).to(device)
            loss = mlm(**batch).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss) * len(batch["input_ids"])
        losses.append(total / len(examples))
        if epoch % 10 == 0 or epoch == 1:
            print(
                f"  TAPT epoch {epoch}: MLM loss {losses[-1]:.4f} ({time.time() - t0:.0f}s)",
                flush=True,
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    mlm.base_model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    info = {"source": snapshot, "n_titles": len(titles), "loss": losses, "params": params} | corpus
    done.write_text(json.dumps(info, indent=2) + "\n")
    return out_dir


def weights_sha256(out_dir: Path) -> str:
    """sha256 của trọng số encoder đã TAPT (MLM trên MPS không tái lập từng bit: DIR là hiện vật)."""
    return hashlib.sha256((out_dir / "model.safetensors").read_bytes()).hexdigest()
