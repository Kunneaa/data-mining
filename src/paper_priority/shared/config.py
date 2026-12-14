"""Cấu hình đọc từ biến môi trường / .env. Không hardcode đường dẫn hay secret.

Đường dẫn tương đối tính từ thư mục chạy lệnh (gốc repo).
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="PAPER_PRIORITY_", extra="ignore")

    log_level: str = "INFO"
    seed: int = 42
    data_dir: str = "data/raw"  # train.csv, Test.csv, Submission.csv (file mẫu Kaggle) — chỉ đọc
    reports_dir: str = "reports"  # tables/ + figures/ dùng trong REPORT.md (được commit)
    artifacts_dir: str = "artifacts"  # submission.csv + cache embedding
    hf_hub_dir: str = "~/.cache/huggingface/hub"  # snapshot MiniLM-L6 / BGE-small khi chưa có cache
    # Các công tắc dưới đây đều tắt ở mô hình nền v4; tổ hợp của từng file nộp: configs/*.env.
    # khối embedding bổ sung, cách nhau bằng dấu phẩy (khoá trong featurize.extra_embeddings)
    extra_blocks: str = ""
    # khoá của khối dự đoán từ encoder tiêu đề fine-tune trong từng fold, vd "bge_small_ft": đọc cache
    # artifacts/title_ft_<khoá>_s<seed>.npz (scripts/build_ft_title_oof.py); rỗng = không dùng
    ft_block: str = ""
    # Science dùng cùng ma trận meta với AVG5S, chỉ đổi cách chọn bài.
    science_screen: bool = False
    # khoá của cache Package V2, vd "pkg_v2": trộn hạng 50/50 bài nộp với Package V2, đọc
    # artifacts/<khoá>_preds.npz (scripts/build_partner_cache.py); rỗng = không trộn
    partner_blend: str = ""
    # True: chạy thêm phân tích đánh giá (ablation bỏ từng nhóm đặc trưng + t-test hiệu chỉnh, nested
    # đúng thủ tục chọn ngưỡng, OOF của pool) và ghi thêm bảng; bài nộp không đổi (REPORT §5.1–5.2)
    analysis: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()


_settings = get_settings()
SEED = _settings.seed
DATA_DIR = _settings.data_dir
TABLES_DIR = str(Path(_settings.reports_dir) / "tables")
FIGURES_DIR = str(Path(_settings.reports_dir) / "figures")
ARTIFACTS_DIR = _settings.artifacts_dir
HF_HUB_DIR = str(Path(_settings.hf_hub_dir).expanduser())
EXTRA_BLOCKS = [k.strip() for k in _settings.extra_blocks.split(",") if k.strip()]
FT_BLOCK = _settings.ft_block.strip()
SCIENCE_SCREEN = _settings.science_screen
PARTNER_BLEND = _settings.partner_blend.strip()
ANALYSIS = _settings.analysis
