# data-mining — luật phát triển đầy đủ

Luật riêng của repo, đọc trước khi sửa code (tóm tắt ở `CLAUDE.md`; luật chung: vault `10-Standards/`, `Project Lifecycle.md`).
Code graph: `~/.cache/devgraph/data-mining/graphify-out/graph.json` — `graphify query "<câu hỏi>" --graph <graph>` tìm code có sẵn, `graphify affected "<file|symbol>" --graph <graph>` trước khi sửa, `graphify extract . --code-only --out ~/.cache/devgraph/data-mining` sau khi đổi code.

## Cấu trúc
```
src/paper_priority/app/        # điểm vào, lắp ráp
src/paper_priority/modules/    # nghiệp vụ — DAG trong pyproject.toml [tool.importlinter]
src/paper_priority/shared/     # hạ tầng không nghiệp vụ
tests/<module>/                # phản chiếu modules/
scripts/package_v2/            # train 27 mô hình Package V2 (PyTorch, boosting), môi trường uv riêng trong train_all.sh
configs/                       # đúng ba cấu hình nộp AVG5S, Science và Blend
```
- `datasets` — đọc dữ liệu thô, dựng lại Test.csv lỗi quote; `TARGET_MIN_ID = 713` là ranh giới pool mục tiêu
- `preprocessing` — làm sạch metadata, bảng full train + test
- `featurize` — TF-IDF/SVD/cụm, embedding đọc từ cache trong `artifacts/`, 39 + 7 đặc trưng theo fold, đặc trưng tĩnh; Apriori 1–3 item và cụm chủ đề cho bảng mô tả
- `modeling` — khối Level-1: LogisticRegression thứ bậc + Ridge
- `evaluation` — metric cuộc thi, mô phỏng split 298, chọn ngưỡng, nested CV, t-test hiệu chỉnh
- `reporting` — bảng luật kết hợp, hồ sơ cụm, 5 hình báo cáo
- `training` — CV lặp 3×5, stacking, khối embedding bổ sung, khối encoder fine-tune trong fold (opt-in, chỉ đọc cache), hiệu chỉnh ngưỡng, ablation theo nhóm, ghi submission; trộn hạng với Package V2 (opt-in, chỉ đọc `artifacts/pkg_v2_preds.npz`)

AVG5S lấy trung bình bốn cột xác suất theo từng ngưỡng của BGE-small, BGE-base, DeBERTa-v3, SPECTER2 và SciBERT trước Level-2. Kiểm ID và fold từng cache. Hai cache khoa học bắt buộc có mã băm của ID và nhãn train. Ba cache cũ chưa có trường này. Chuyển giá trị trung bình qua float32 đúng như bản gốc.

Science bật `PAPER_PRIORITY_SCIENCE_SCREEN=true` cho `ft_avg5s`. Chỉ đổi điểm chọn bài thành 50% điểm worthwhile của stack, 25% xác suất nhãn trên 1 của SPECTER2 và 25% của SciBERT. Giữ `beta=0`, `keep=0.58` và xếp theo gain của AVG5S. Bảng và hình dùng chung với AVG5S. Xem log `Science OOF` cho kết quả sau lọc. Không bật cùng `PARTNER_BLEND`.

Cấu hình Blend chạy AVG3 một lần và dùng `artifacts/pkg_v2_preds.npz` để học lại tầng kết hợp của Package V2. Sau khi căn ID, `partner_blend.py` lấy trung bình hạng phần trăm của hai danh sách. Bảng và hình mô tả AVG3 trước khi trộn. Điểm sau khi trộn nằm ở dòng log `Partner blend OOF [blend]`.

Chỉ cần `scripts/package_v2/` và `scripts/build_partner_cache.py` khi dựng lại cache (README §7). Khi đổi mã này, so dự đoán với cache đã commit (REPORT §5.2.5).

## Lệnh
```bash
uv sync                                   # Python 3.14, version ghim trong uv.lock
uv run paper_priority                     # pipeline mặc định (v4) từ gốc repo, khoảng 2 phút
PAPER_PRIORITY_REPORTS_DIR=$(mktemp -d) uv run --env-file configs/blend-avg3-pkgv2.env paper_priority   # hoặc e5-avg5s.env, e5-avg5s-science.env
uv run pytest                             # test (gate: --cov --cov-fail-under=98)
uv run ruff check . && uv run ruff format --check .
uv run lint-imports                       # luật kiến trúc
uv run python scripts/check_structure.py  # luật cấu trúc (đọc .devvault.toml)
GOLDEN_RAW=$HOME/Kunne/Inputs/data-mining/golden-raw bash tests/golden/run_goldens.sh . "${TMPDIR:-/tmp}/data-mining-golden" check   # mốc mặc định v4 và 3 bản nộp
uvx --with six kaggle competitions submissions assignment-data-mining-261   # bài đã nộp + điểm Public
uvx --with six kaggle competitions submit assignment-data-mining-261 -f <file.csv> -m "<mô tả>" --wait   # nộp, chờ điểm
```
**Gate** = danh sách `gate` trong `.devvault.toml` (ruff check + format, `lint-imports`, `check_structure.py`, pytest có coverage ≥ 98%), phải xanh trước khi commit; CI chạy đúng danh sách đó. Không thêm `noqa`/per-file-ignores mới để qua kiểm tra (R-54). Lệnh cho bảng báo cáo, phân tích đánh giá, pseudo-test và dựng cache: README §5–6.

## Luật riêng của dự án
- `data/raw/` chỉ đọc (DS-01). Output: `artifacts/submission.csv`, `reports/tables/`, `reports/figures/`.
- `reports/submissions/` giữ nguyên từng byte ba CSV của bộ final (Rules §5). Mốc báo cáo v4 chạy theo mặc định, không cần file cấu hình. Tag `archive/full-experiments` lưu CSV và cấu hình v4. Commit `86bc65b` lưu F và AVG3 độc lập.
- Golden tạo từng CSV mới trong bản sao không có `reports/` hoặc `.env`. Thư mục đích giữ `submission.<nhãn>.<tên>.csv` để so với file gốc bằng `cmp` (README §4). AVG5S và Science đặt `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` và `VECLIB_MAXIMUM_THREADS` bằng 2. Blend và v4 dùng mặc định.
- **Mô hình đóng băng từ 2026-11-24**: không thí nghiệm train mới trừ khi người dùng yêu cầu. Không đổi hành vi mặc định hay của cấu hình trong `configs/`: golden của mọi cấu hình (`tests/golden/`, cấu hình ở README §4) phải khớp; thay đổi ảnh hưởng dự đoán phải là công tắc opt-in.
- Đổi gì ảnh hưởng dự đoán → đo bằng 3×5 CV trên `id >= 713` + mô phỏng split 298, so theo fold bằng t-test hiệu chỉnh (`PAPER_PRIORITY_ANALYSIS`, `scripts/compare_runs.py`, chạy trong worktree `b9946fc` như mục dưới); thay đổi chỉ chạm hàng test → `scripts/pseudo_test.py`. Ghi số vào REPORT.
- Chống overfit pool (pool `id >= 713` đã qua nhiều cấu hình; quy tắc từ 2026-11-25, vault ADR-0009):
  - Ghi quy tắc nhận + **một** ứng viên vào Log vault **trước** khi chạy; không thêm cấu hình sau khi thấy số; số từng fold hay venue của ứng viên trượt không dùng để thiết kế ứng viên sau.
  - Tiêu chí gốc trước 13/12, dùng để đối chiếu trong REPORT. Nhận khi ở cả 3 seed 42/43/44: ΔAUC(y>1) ≥ +0.010 hoặc ΔPriv-298 ≥ +0.005, **và** p hiệu chỉnh < 0.05 / N, N = số cấu hình đã đo trên pool tính cả ứng viên (`compare_runs.py --tested N`).
  - Theo tiêu chí gốc, vào bộ final chỉ khi hiệu AUC trên nhóm phụ 713 bài `id < 713` là dương (`early_rows_check.py`); ghi sd và hiệu theo venue vào REPORT. Không còn bước xác nhận trên seed mới: seed mới chỉ chia lại cùng các bài của pool (đã dùng 42–50).
  - CV lịch sử dùng chung ma trận đặc trưng Level-2 giữa các fold. Quy tắc gốc yêu cầu xác nhận trên tập giữ ngoài. Bộ ba ngày 14/12 chỉ có kiểm chứng ghép cặp. Nhóm 713 bài sớm là phép kiểm bổ trợ.
  - Từ 2026-12-13 (chủ dự án quyết định): ứng viên tốt hơn bộ hiện tại trên mô phỏng ghép cặp ở cả 3 seed là đủ để vào bộ final, không cần đạt ngưỡng trên. Ngưỡng và kết quả vẫn ghi vào REPORT; vẫn đo bằng CV, không bằng Public.
  - Ghi lựa chọn dự kiến **trước** khi xem điểm Public của file mới. Ngày 14/12 nhóm đối chiếu lại sau khi biết điểm, dùng phép so ghép cặp đã định trước ở cả 3 seed và 2 kịch bản (REPORT §5.2.6).
  - Bộ final đã chốt nên `main` không còn script chọn bài (`compare_runs`, `early_rows_check`, `final_set_sim`, `compare_holdout_sets`) cùng các đầu vào riêng của chúng (`oof_early.csv`, `fold_fingerprints`, `cohort`). Đo ứng viên mới: checkout cả repo ở `b9946fc` vào worktree riêng, chạy cả phân tích lẫn so sánh ở đó; chép riêng script về `main` thì không chạy được.
  - Phần gỡ khỏi `main` ngày 12/12 (mã, cấu hình, cache, REPORT bản đủ) nằm ở tag `archive/full-experiments`. F2, F3, P, V1–V4 và khối itemset/topic đã mất mã từ trước, không chạy lại được.
- Không tinh chỉnh hay chọn cấu hình theo Public LB (Rules §7). Cấm dò nhãn ẩn và gán nhãn tay cho test.
- Kaggle: 3 lượt nộp mỗi ngày (reset 07:00 GMT+7), CLI đăng nhập một lần bằng `uvx --with six kaggle auth login`. Chỉ nộp bản cải thiện đã qua quy tắc nhận bằng CV — không nộp để dò leaderboard, không nộp lại file đã có điểm. Khi đổi bộ Final đã duyệt, đồng bộ `configs/`, bản tải theo ID trong `reports/submissions/`, golden, README §4 và REPORT §5.5. Các lượt thử còn lại ghi ở `docs/public-observations.md`.
- Dữ liệu ngoài và model pretrained phải trích dẫn trong REPORT; việc dùng metadata test không giám sát phải được công bố (Rules §7).
- Cache trong `artifacts/` là tham chiếu để tái lập từng byte: không dựng lại đè lên file đã commit.

## Trước khi viết code
1. Code mới thuộc module nào? Không rõ → hỏi. Không tạo thư mục cấp cao mới.
2. Đi bậc thang tối giản (R-33): có cần không → codebase đã có chưa (`graphify query`, grep) → thư viện chuẩn → dependency đã cài → mới viết bản ngắn nhất. Không trừu tượng hoá sớm (R-34).
3. Cần import module khác? Chỉ qua public API (`from paper_priority.modules.x import ...`) và cạnh đó phải có trong DAG; cạnh mới → sửa contract + ADR.
4. Chỉ sửa đúng phạm vi yêu cầu; việc khác thấy được → ghi vào mục Tồn đọng của MOC.

## Sau khi viết code
- Chạy Gate + golden (`[golden] run` trong `.devvault.toml`; đổi golden có chủ đích → cập nhật mốc `tests/golden/golden.ref.*.txt` và ghi Log). Coverage không dưới `coverage_floor`. Public API module đổi → cập nhật note `data-mining.<module>` trong vault.
