"""Điểm vào: chạy toàn bộ pipeline và ghi Submission.csv."""

from pathlib import Path

from paper_priority.modules.preprocessing import load_and_clean_data
from paper_priority.modules.training import run_cv_and_predict
from paper_priority.shared.config import DATA_DIR, get_settings
from paper_priority.shared.logger import setup_logging


def main() -> None:
    setup_logging(get_settings().log_level)
    full_df, sample_sub = load_and_clean_data(
        str(Path(DATA_DIR) / "train.csv"),
        str(Path(DATA_DIR) / "Test.csv"),
        str(Path(DATA_DIR) / "Submission.csv"),
    )
    run_cv_and_predict(full_df, sample_sub)


if __name__ == "__main__":
    main()
