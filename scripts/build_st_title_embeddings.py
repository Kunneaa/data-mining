"""Cache embedding tiêu đề từ một mô hình sentence-transformers cho khối tuỳ chọn của pipeline.

torch và sentence-transformers KHÔNG thuộc dependency của project: chạy trong môi trường uv tạm, ví dụ
  uv run --with torch --with sentence-transformers python scripts/build_st_title_embeddings.py \
      --model Qwen/Qwen3-Embedding-0.6B --key qwen3e_06b_t
Ghi artifacts/title_emb_<key>.npz (không ghi đè): ids, emb (float16, đã chuẩn hoá L2), model, revision (commit của
snapshot HF), prompt — theo đúng thứ tự bảng full (train + test) của load_and_clean_data. Pipeline chỉ
đọc cache này (featurize/extra_embeddings.py, PRECOMPUTED_TITLE_EMBEDDINGS); không dùng nhãn.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from paper_priority.modules.preprocessing import load_and_clean_data
from paper_priority.shared.config import ARTIFACTS_DIR, DATA_DIR

# instruction cho phía query của mô hình nhận chỉ dẫn (Qwen3-Embedding: "Instruct: ...\nQuery:")
TOPIC_PROMPT = "Instruct: Represent the research topic of this computer science paper title\nQuery:"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="HF repo id, e.g. Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--key", required=True, help="block key: writes artifacts/title_emb_<key>.npz")
    ap.add_argument("--revision", default=None, help="HF commit to pin (default: latest)")
    ap.add_argument("--prompt", default=TOPIC_PROMPT, help="text prepended to every title")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument(
        "--dtype",
        default=None,
        choices=["float16", "bfloat16", "float32"],
        help="weights dtype (default: the library default, as used for qwen3e_06b_t)",
    )
    args = ap.parse_args()
    out = Path(ARTIFACTS_DIR) / f"title_emb_{args.key}.npz"
    if out.exists() or out.is_symlink():
        ap.error(f"{out} already exists; set PAPER_PRIORITY_ARTIFACTS_DIR to a new directory")

    import torch
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    d = Path(DATA_DIR)
    full, _ = load_and_clean_data(
        str(d / "train.csv"), str(d / "Test.csv"), str(d / "Submission.csv")
    )
    local = snapshot_download(args.model, revision=args.revision)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    kwargs = {"model_kwargs": {"dtype": getattr(torch, args.dtype)}} if args.dtype else {}
    model = SentenceTransformer(local, device=device, **kwargs)
    model.max_seq_length = 64
    emb = model.encode(
        full["clean_title"].tolist(),
        prompt=args.prompt,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        staged = Path(temporary) / out.name
        np.savez_compressed(
            staged,
            ids=full["id"].to_numpy(),
            emb=emb.astype(np.float16),
            model=np.array(args.model),
            revision=np.array(Path(local).name),
            prompt=np.array(args.prompt),
        )
        out.hardlink_to(staged)
    print(f"{out}: {emb.shape} from {args.model}@{Path(local).name} on {device}")


if __name__ == "__main__":
    main()
