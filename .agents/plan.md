# Plan — data-mining (hạn nộp 15/12/2026 06:59 GMT+7)

Đợt 1–4 và R56 đã xong, nội dung ở vault `Logs/data-mining Log 2026-12-13 — kế hoạch Đợt 1–4 chuyển khỏi repo.md`.

## Đợt 5 — H: pipeline thống nhất AVG3 + Package V2 (N = 61; đề xuất 12/12, chủ dự án duyệt 12/12; chọn cách B, train lại từ đầu, không chờ npz)

Căn cứ: `Package/` là lời giải của một thành viên nhóm; chủ dự án báo giảng viên đã đồng ý kết hợp (12/12). Công thức và quy tắc nhận ghi
trước khi có số: `~/Backups/data-mining/blend-package-2026-12-12/RULE.md` (trung bình hạng 50/50, số bài giữ = trung bình hai file; không đổi sau).
Đã nộp thử 12/12: `blend-avg3-pkgv2.csv` sha d3d1a426…, submission `59750721`, Public 0.67257 (quan sát; không dùng để chọn Private).

1. [x] **Nguồn dự đoán Package** (ngoài repo). A: 27 file `outputs/preds_*.npz` của thành viên, dựng lại đúng `submission_v2.csv`.
   B (không có A trước trưa 13/12): train lại trên M1 Pro, ước ~12 giờ (đo 12/12: encoder large ~74 phút, base ~20 phút mỗi lượt tiêu đề);
   chạy đủ 5 epoch, không chọn epoch theo fold chấm. B cho file V2 và bản trộn khác bản đã nộp.
2. [x] **Chấm** `score_blend.py` so AVG3 ở seed 42/43/44; E[max] của bộ ba khi bản trộn thay từng file. Một công thức, không dò trọng số.
3. [x] **Đưa vào repo** (nhánh `h/blend-pkgv2`): mã gốc của Package (không có `train.csv`, `Test_fixed.csv`) ở nhánh Git riêng `teammate-package`;
   cache dự đoán gộp `artifacts/pkg_v2_preds.npz`; tầng trộn V2 + bước trộn hạng trong `modules/training` sau công tắc opt-in, mặc định tắt;
   `configs/blend-avg3-pkgv2.env`; file đã nộp vào `reports/submissions/`; test. Một lệnh ra file nộp, khớp sha với file được chọn.
4. [ ] **Cổng**: gate xanh, golden 8 cấu hình cũ KHOP + mốc mới, `reviewer` soát diff.
5. [ ] (còn: thành viên, đóng góp, sự đồng ý của giảng viên, chủ dự án cung cấp) **Báo cáo**: REPORT/README thêm phương pháp, trích dẫn OpenAlex/Crossref và encoder mới, thành viên + đóng góp, sự đồng ý của giảng viên;
   thêm lượt 59750721 vào `docs/public-observations.md`.
6. [ ] **Chủ dự án quyết**: bộ Private trên Kaggle, merge, push. Xong trước tối 14/12 (hạn 15/12 06:59). Trượt hoặc trễ → giữ F, F keep 0.64, AVG3.

Kết quả 13/12: train lại đủ 27 mô hình (cách B), chấm một lần: bản trộn hơn AVG3 +0.0017 / +0.0012 / +0.0017 ở seed 42/43/44, dưới ngưỡng +0.005 → **TRƯỢT**.
Tầng trộn khớp mã gốc (cùng 358 bài, lệch ≤ 1e-6). E[max] khi bản trộn thay F keep 0.64: −0.0003 đến +0.0029 (`emax_set.py`, `~/Backups/data-mining/blend-package-2026-12-12/`).
**Chủ dự án quyết định 13/12 (sau khi thấy kết quả): tốt hơn là cập nhật, không cần đạt ngưỡng; bản trộn thay F keep 0.64.** Đã nộp `59784272`, Public 0.67286,
sha 2a7def3d…, cấu hình `configs/blend-avg3-pkgv2.env`. Còn: chọn bài trên trang Kaggle, push cả nhánh `teammate-package`, lát 6.

## Đợt 6 — L/H: tinh gọn repo quanh bộ final, theo Rules CO3029 (chủ dự án duyệt 12/12)

Nguyên tắc: `main` chỉ giữ thứ tạo ra hoặc chứng minh bộ final. Phần thí nghiệm không được chọn gỡ khỏi `main`, vẫn xem được ở tag `archive/full-experiments`
tạo trước khi xoá (bài nộp và số liệu không đổi). Không viết lại lịch sử Git. Mỗi lát một commit; gate + golden của các cấu hình giữ lại phải KHOP.

1. [x] **Tag** `archive/full-experiments` tại `d25bb1d` (cục bộ; REPORT trỏ tới tag nên cần push tag khi nộp).
2. [x] **Gỡ thí nghiệm không chọn** (H: `configs/`, `artifacts/`):
   - script: `ft_tapt`, `fetch_dblp_titles`, `ft_references`, `fetch_external_metadata`, `build_external_embeddings`, `build_st_title_embeddings`, `public_vs_cv` (859 dòng) + 2 test của chúng (139 dòng);
   - cấu hình + golden: `e5ext-keep056`, `e5-qwen4b-tuned`, `e5large-keep060`, `e5large-keep056`;
   - cache: `title_emb_qwen3e_4b_t.npz`, `artifacts/external/*` (23 MB / 38 MB).
   Giữ: `v4` (mốc so sánh của mọi bảng REPORT), F, F keep 0.64, AVG3, bản trộn nếu đạt; 14 file trong `reports/submissions/`.
3. [x] **Gọn mã**: bỏ công tắc chỉ phục vụ phần đã gỡ (`SELECT=ems`, `TUNE_EXTRA_BLOCKS`, khối external/precomputed, 5 encoder e5/bge/gte không dùng);
   `build_ft_title_oof.py` (568 dòng) bỏ chế độ TAPT/DAPT/R42/k-NN; hàm C901 > 10 còn lại; thu `__all__`.
4. [x] **README** ~5.300 → ~2.000 từ, đúng các mục Rules §5: dữ liệu, môi trường, lệnh, kiểm định, tái lập từng file final, phần cứng, giới hạn.
5. [x] **REPORT** ~21.000 → ~10.000 từ, theo đúng 7 tiêu chí Rules §6: thân bài giữ; phụ lục A/D/E/F (nhật ký sàng lọc) gộp thành một bảng ứng viên + một bảng chọn bộ final, chi tiết trỏ tag.
   Thêm Package V2, encoder mới, OpenAlex/Crossref; thành viên, MSSV, đóng góp. Mọi số lấy từ bảng hiện có, không tính lại.
6. [ ] **Cổng**: gate, golden (sau khi train xong), `reviewer`, clone sạch chạy lại từng file final, khớp sha.

Thứ tự theo hạn 15/12 06:59: 1–3 tối 12/12 – sáng 13/12; kết quả Đợt 5 trưa 13/12; 4–5 chiều 13/12; 6 trước tối 14/12. Trễ → dừng ở lát gần nhất đã xanh.

Kết quả 12/12: lát 2 `75f27c7`, lát 3 `dea34f3` (ruff C901 ≤ 10 sẵn, không chẻ thêm hàm); README 5.353 → ~1.760 từ, REPORT 21.208 → ~10.100 từ. Golden 4 cấu hình
khớp sau lát 3. `reports/tables/public_vs_cv.csv` giữ lại làm bằng chứng cho REPORT §5.2.1. Còn: mục Package V2 trong REPORT (sau Đợt 5), thành viên/MSSV, lát 6.

## Đợt 7 — xem lại nghiên cứu theo tiêu chí "tốt hơn là giữ" (chủ dự án yêu cầu 13/12)

Quy tắc, danh sách ứng viên và số đo: `~/Backups/data-mining/relook-2026-12-13/` (`RULE.md` ghi trước mỗi vòng). Tốt hơn = hơn bản trộn hiện tại ở cả 3 seed trên OOF.
1. [x] Vòng 1: 28 ứng viên từ thí nghiệm cũ, không cái nào hơn ở cả 3 seed. Chọn cái tốt nhất trên nửa pool cho −0.0029 ở nửa kia.
2. [x] Vòng 1b–1c: 91 bộ ba; chọn bộ tốt nhất trên nửa pool cho −0.0004 ở nửa kia → giữ bộ hiện tại.
3. [x] Vòng 2: khối fine-tune ghép thêm cache có sẵn (DAPT, VFT, e5-large): cả 4 thua bản trộn.
4. [ ] Vòng 3: SPECTER2 và SciBERT fine-tune trong fold; seed 42 trước. Dừng lúc 18:00 ngày 14/12.
5. [x] Vòng 4: bản nested của Phước (`59538092`, Public 0.67483): không hơn ở cả 3 seed, giữ bộ hiện tại.
6. [ ] Ứng viên đạt → đưa vào repo và xin duyệt lượt nộp; không đạt → ghi một dòng vào REPORT.
