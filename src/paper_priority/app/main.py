"""Điểm vào: chạy toàn bộ pipeline và ghi Submission.csv."""

from paper_priority.modules.preprocessing import load_competition_data
from paper_priority.modules.training import run_cv_and_predict
from paper_priority.shared.config import DATA_DIR, get_settings
from paper_priority.shared.logger import setup_logging


def main() -> None:
    setup_logging(get_settings().log_level)
    full_df, sample_sub = load_competition_data(DATA_DIR)
    run_cv_and_predict(full_df, sample_sub)


if __name__ == "__main__":
    main()
