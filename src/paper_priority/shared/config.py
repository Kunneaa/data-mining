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
    # Bốn công tắc dưới đây đều tắt ở bài nộp mặc định v4; tổ hợp của từng file nộp: configs/*.env.
    # khối embedding bổ sung, cách nhau bằng dấu phẩy (khoá trong featurize.extra_embeddings)
    extra_blocks: str = ""
    # tỷ lệ giữ (priority > 0) cố định, vd "0.60"; rỗng = tỷ lệ đã hiệu chỉnh. beta vẫn lấy từ bước
    # hiệu chỉnh (REPORT §5.2.2)
    keep: str = ""
    # "ems": số bài giữ do kỳ vọng metric của chính lô quyết định, thay cho tỷ lệ `keep` (ADR-0010);
    # rỗng = chọn theo `keep` như cũ
    select: str = ""
    # True: khối embedding bổ sung chọn (C, alpha) bằng CV lồng trong hàng tham chiếu của từng fold
    # thay cho C = 1, alpha 12/15 (bài final T2, REPORT §5.2.1)
    tune_extra_blocks: bool = False
    # khoá của khối dự đoán từ encoder tiêu đề fine-tune trong từng fold, vd "bge_small_ft": đọc cache
    # artifacts/title_ft_<khoá>_s<seed>.npz (scripts/build_ft_title_oof.py); rỗng = không dùng
    ft_block: str = ""
    # khoá của cache Package V2, vd "pkg_v2": trộn hạng 50/50 bài nộp với Package V2, đọc
    # artifacts/<khoá>_preds.npz (scripts/build_partner_cache.py); rỗng = không trộn
    partner_blend: str = ""
    # True: chạy thêm phân tích đánh giá (ablation bỏ từng nhóm đặc trưng + t-test hiệu chỉnh, nested
    # đúng thủ tục chọn ngưỡng, OOF của pool) và ghi thêm bảng; bài nộp không đổi (REPORT §5.1–5.2)
    analysis: bool = False
    # Khi analysis bật, chỉ xuất mô hình đủ cột cần cho compare_runs.py, bỏ các biến thể loại nhóm.
    compare_only: bool = False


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
TUNE_EXTRA_BLOCKS = _settings.tune_extra_blocks
FT_BLOCK = _settings.ft_block.strip()
PARTNER_BLEND = _settings.partner_blend.strip()
ANALYSIS = _settings.analysis
COMPARE_ONLY = _settings.compare_only
KEEP_OVERRIDE = float(_settings.keep) if _settings.keep.strip() else None
if KEEP_OVERRIDE is not None and not 0.0 < KEEP_OVERRIDE <= 1.0:
    raise ValueError(f"PAPER_PRIORITY_KEEP must be in (0, 1], got {_settings.keep!r}")
if _settings.select.strip().lower() not in ("", "ems"):
    raise ValueError(f"PAPER_PRIORITY_SELECT must be empty or 'ems', got {_settings.select!r}")
SELECT_EMS = _settings.select.strip().lower() == "ems"
if SELECT_EMS and KEEP_OVERRIDE is not None:
    raise ValueError("PAPER_PRIORITY_SELECT=ems and PAPER_PRIORITY_KEEP cannot be combined")
