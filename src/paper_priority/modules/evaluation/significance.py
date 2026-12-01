"""t-test hiệu chỉnh khi so hai mô hình trên cùng các fold CV lặp (Nadeau & Bengio 2003).

Các fold CV dùng chung phần lớn tập train nên phương sai mẫu của hiệu số theo fold đánh giá thấp phương
sai thật, và t-test ghép cặp thường vì thế "có ý nghĩa" quá dễ. Bản hiệu chỉnh nhân phương sai với
1/J + n_test/n_train, J = số fold (k·r với CV k-fold lặp r lần, Bouckaert & Frank 2004), df = J − 1.
"""

import numpy as np
from scipy import stats


def corrected_resampled_ttest(diffs: np.ndarray, n_train: int, n_test: int) -> tuple[float, float]:
    """(t, p hai phía) cho trung bình hiệu số theo fold `diffs` (≥ 2 giá trị hữu hạn)."""
    d = np.asarray(diffs, dtype=float).ravel()
    if d.size < 2:
        raise ValueError(f"need at least 2 per-fold differences, got {d.size}")
    if not np.isfinite(d).all():
        raise ValueError("per-fold differences must be finite")
    if n_train <= 0 or n_test <= 0:
        raise ValueError(f"n_train and n_test must be positive, got {n_train} and {n_test}")
    mean = float(d.mean())
    if np.ptp(d) == 0.0:  # mọi fold cùng một hiệu số: phương sai 0
        return (0.0, 1.0) if mean == 0.0 else (float(np.copysign(np.inf, mean)), 0.0)
    t = mean / np.sqrt((1.0 / d.size + n_test / n_train) * d.var(ddof=1))
    return float(t), float(2.0 * stats.t.sf(abs(t), df=d.size - 1))
