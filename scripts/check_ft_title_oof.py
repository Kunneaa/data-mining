"""Kiểm rò rỉ nhãn của scripts/build_ft_title_oof.py (REPORT §5.2.1). Cần torch như script đó:
  uv run --with torch --with sentence-transformers python scripts/check_ft_title_oof.py [--model e5_large]
Chạy trên CPU (tất định) với lịch huấn luyện thu nhỏ (2 mô hình trong fold, tối đa 2 epoch; logic giữ
nguyên), 200 hàng tham chiếu và 60 hàng đánh giá lấy từ train:
  A. đổi nhãn của hàng đánh giá -> dự đoán của chính chúng không đổi một bit nào;
  B. đổi nhãn của hàng tham chiếu -> dự đoán đổi (đối chứng dương);
  C. fit thêm một fold có nhãn của hàng đánh giá rồi chạy lại fold cũ -> y nguyên, tức mỗi lần fit bắt
     đầu lại từ trọng số pretrained và không mang trạng thái từ fold trước sang.
Khoảng 1 phút (bge_small), 5 phút (e5_large); in ba độ lệch lớn nhất và thoát với mã khác 0 nếu một kiểm tra hỏng.
"""

import argparse
from pathlib import Path

import build_ft_title_oof as ft
import numpy as np

from paper_priority.modules.preprocessing import load_and_clean_data
from paper_priority.modules.training import early_paper_weights
from paper_priority.shared.config import DATA_DIR

N_REF, N_EVAL = 200, 60


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=sorted(ft.BACKBONES), default="bge_small")
    backbone = ft.BACKBONES[ap.parse_args().model]
    ft.MAX_EPOCHS, ft.N_INNER = 2, 2
    d = Path(DATA_DIR)
    full, _ = load_and_clean_data(
        str(d / "train.csv"), str(d / "Test.csv"), str(d / "Submission.csv")
    )
    labels = full["Label"].to_numpy(dtype=float)
    rows = np.random.default_rng(0).permutation(np.where(full["is_test"] == 0)[0])
    ref, ev = rows[:N_REF], rows[N_REF : N_REF + N_EVAL]
    snapshot = ft.download(backbone)
    titles = full["clean_title"].tolist()
    weights = early_paper_weights(full["id"].to_numpy())

    def predict(y: np.ndarray, model: ft.TitleOrdinalModel | None = None) -> np.ndarray:
        model = model or ft.TitleOrdinalModel(snapshot, titles, y, weights, "cpu", backbone)
        return ft.fold_predictions(model, ref, [ev], seed=7)[0]

    base_model = ft.TitleOrdinalModel(snapshot, titles, labels, weights, "cpu", backbone)
    base = predict(labels, base_model)
    flipped_eval, flipped_ref = labels.copy(), labels.copy()
    flipped_eval[ev] = 6.0 - flipped_eval[ev]
    flipped_ref[ref] = 6.0 - flipped_ref[ref]
    d_eval = float(np.abs(predict(flipped_eval) - base).max())
    d_ref = float(np.abs(predict(flipped_ref) - base).max())
    # một fold "bẩn": hàng đánh giá nằm trong hàng tham chiếu, mô hình thấy nhãn của chúng
    ft.fold_predictions(base_model, np.concatenate([ref, ev]), [ev], seed=9)
    d_state = float(np.abs(predict(labels, base_model) - base).max())

    print(f"A  evaluation labels flipped: max |change| = {d_eval} (must be 0)")
    print(f"B  reference labels flipped:  max |change| = {d_ref:.4f} (must be > 0)")
    print(f"C  fold rerun after a fit on those labels: max |change| = {d_state} (must be 0)")
    if d_eval != 0 or d_state != 0 or d_ref < 1e-3:
        raise SystemExit("LEAK CHECK FAILED")
    print(f"OK ({backbone.key}): evaluation-row predictions do not depend on their own labels")


if __name__ == "__main__":
    main()
