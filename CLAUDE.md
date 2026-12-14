# data-mining — hướng dẫn cho AI

Pipeline Kaggle CO3029 "Assignment Data Mining - 261": xếp ưu tiên đọc 596 bài báo (luật kết hợp, phân cụm, phân loại, hồi quy, stacking hai tầng). Hạn nộp 15/12/2026 06:59 (GMT+7).

- Chuẩn **DevVault 2.0** (`.devvault.toml`: gate + `coverage_floor`, golden `tests/golden/`; `AGENTS.md` → symlink file này) · Profile **Data Science & AI** · đọc trước vault `~/Documents/DevVault/20-Projects/data-mining/data-mining — MOC.md`
- **Luật riêng đầy đủ** (module, lệnh, quy tắc nhận ADR-0009, Kaggle): `docs/dev-guide.md`, đọc trước khi sửa code
- Graph: `graphify extract . --code-only --out ~/.cache/devgraph/data-mining` sau khi đổi code, rồi `graphify query|affected`

## Cấu trúc
`src/paper_priority/{app,modules,shared}`, `tests/<module>/`, `configs/*.env` (AVG5S, Science, Blend). v4 là mốc mặc định. AVG3 là một nhánh của Blend. `scripts/package_v2/` train 27 mô hình Package V2 cho bản trộn (môi trường uv riêng; pipeline chỉ đọc cache). DAG: training → reporting · modeling · featurize · preprocessing → evaluation · datasets (`[tool.importlinter]`). Chạy: `uv run paper_priority`.

## Gate
`gate` của `.devvault.toml` xanh trước commit (CI chạy đúng danh sách đó); chạm pipeline → `[golden] run`. Không thêm `noqa`/per-file-ignores (R-54).

## Luật riêng
- Mô hình đóng băng từ 24/11: không đổi hành vi mặc định hay cấu hình trong `configs/` (thuộc `high_risk_paths`, đi đường H); đổi dự đoán chỉ qua công tắc opt-in, đo theo quy tắc nhận ADR-0009.
- Không chọn cấu hình theo Public LB, không dò nhãn ẩn. Nộp Kaggle chỉ khi đã qua quy tắc nhận và được duyệt.
- `data/raw/` thuộc `deny_paths`: AI không sửa. `reports/submissions/` và cache embedding đã commit trong `artifacts/` giữ nguyên từng byte; thêm file nộp hay cache mới đi đường H (`high_risk_paths`).

## Skill và đường của việc
- Câu gọi → skill: **Bảng định tuyến** trong `~/Documents/DevVault/10-Standards/Project Lifecycle.md`. Không dùng `/simplify`, `/code-review`, `/init`, `engineering:*`.
- Cỡ và rủi ro → đường S, M, L, H: bảng **Bốn đường** cùng note. Đường M trở lên có vai `reviewer` soát diff trước khi commit. Vòng đời, quy ước chung: cùng note. Một phiên một việc.
- Dữ liệu riêng: `private_paths` trong `.devvault.toml` (`data`). AI không sửa `deny_paths`.
- Việc cần duyệt: luật lõi toàn cục (`~/.claude/CLAUDE.md`).
