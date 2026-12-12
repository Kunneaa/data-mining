# Plan — đợt nộp Public 2026-12-03 → 2026-12-14 (dùng hết lượt)

Đường **L** + phần **H** (nộp Kaggle), chủ dự án yêu cầu và duyệt nộp hết (03/12). Log vault:
`Logs/data-mining Dev 2026-12-03 — đợt nộp Public N56–N58.md`; rà soát: `… — rà soát toàn bộ và chốt Private.md`.

## Trạng thái (03/12 chiều)
- Đã nộp 4 (R42, F-BB s42, F-DB s42, R43); còn 33 (04–14/12), hàng `kaggle-queue-2026-12-03/order.tsv` chốt trước điểm.
- Runner tách rời `daily_runner.py` (nohup + caffeinate), bảng `scoreboard.md`, biên nhận `receipts.tsv`.
- N56–N59 trượt ADR-0009. Bộ Private giữ 58546335 / 58870182 / 58878143 (AVG3 rút: thiết kế sau khi thấy Public),
  trừ khi AVG3 qua holdout dự trữ (cohort 20261130, quy tắc ghi trước ở Log N56–N58 §Holdout dự trữ) đang chạy nền:
  `~/Backups/data-mining/reserve-avg3-2026-12-03/` → `decision.json`; đạt thì `decide.py` đưa AVG3 lên đầu `order.tsv`.
- `daily_runner.py` đã vá (03/12): dòng có "PRIVATE CANDIDATE" không gắn hậu tố "Private unchanged"; runner đã khởi động
  lại 03/12 15:24 (PID 95506) với bản vá.
- README §5/§9 và REPORT §5.2.1/§5.2.2 cập nhật 03/12.
- `order.proposed.tsv` + `inventory.md` (xếp theo CV) chỉ để tham khảo: chủ dự án chọn giữ `order.tsv` đã chốt trước điểm (03/12).

## Còn lại
1. [x] Holdout dự trữ AVG3 đạt (04/12): AVG3 nộp `59323710`; README/REPORT commit 57ab4c4, MOC + Log cập nhật.
   - [x] Private trên web Kaggle đã đổi: 59323710 thay 58546335 (kiểm trên web 07/12).
2. [x] `outer_validation.py` giữ log lần lỗi thành `pipeline.failed-<n>.log` + test (04/12).
2b. [x] Rà soát 04/12: sửa câu "cohort dự trữ unused/clean" (cohort ⊂ pool); runner đổi hậu tố "not selected for Private", khởi động lại PID 9711. Gỡ R46/R47/R48/R52/ens-f-s42-44 (gần trùng F) và 5 file keep (dò cutoff Public) → 21 file, hết hàng ~11/12.
2c. [x] 07/12: runner chết khi máy khởi động lại (05/12 ~01:24 UTC) → mất 3 lượt ngày 06/12. Khởi động lại 07/12 06:18 UTC
   (PID 30759, cùng lệnh nohup + caffeinate). 07/12 đã nộp R50 s42 59478260, V1 s42 59478326, F-EMS s42 59478375; còn 20 file / 21 lượt (08–14/12).
   Sau mỗi lần khởi động lại máy: `pgrep -fl daily_runner`, chết thì chạy lại.
3. Mỗi vài ngày: cập nhật bảng quan sát Public (từ lát 3 Đợt 4: `docs/public-observations.md`, trước đó README §5) từ `scoreboard.md` (ID + Public), không đổi Private.
   - [x] 07/12: thêm 6 lượt 05/12 + 07/12 (đến 59478375), commit 35be560. 08/12: thêm 3 lượt (đến 59517254), commit 0c005bc. Lần tới: sau lượt 14/12.
   - [x] 08/12: REPORT.md sửa câu "chưa nộp" của R49/R50/R51/R53 (4 đoạn + 1 hàng bảng), đã push.
4. [x] Tổng kết đợt làm sớm 08/12 khi runner dừng (Đợt 4 lát 5, c16069d); phần Đợt 1 đóng.

## Đợt 2 — dùng 9 lượt dư (chủ dự án chọn 04/12: AVG3 s43/44, DAPT, learning curve)
Đường L. Quy tắc DAPT ghi trước ở Log vault `data-mining Dev 2026-12-04 — DAPT và learning curve.md`.
1. [x] AVG3 s43/s44 (file có sẵn từ sàng 03/12) thêm cuối `order.tsv` → 23 file / 30 lượt.
2. [x] DAPT BGE-small (N = 60, α 0.05/60), code trong `scripts/`, sản phẩm ngoài repo (`~/Backups/data-mining/dapt-2026-12-04/`):
   a. `scripts/fetch_dblp_titles.py`: tải tiêu đề DBLP của danh sách venue cố định (chỉ gửi tên venue, không gửi dữ liệu project) → `corpus.txt`.
   b. `ft_tapt.adapt` + `build_ft_title_oof.py`: `--tapt-corpus FILE` (DAPT = tiêu đề corpus + train + test, 10 epoch, tham số MLM khác giữ như TAPT); test.
   c. Cổng → reviewer → commit; chạy nền MLM → FT s42/43/44 → sàng ADR-0009 + bài sớm → 3 file vào cuối hàng (quan sát; qua quy tắc thì chủ dự án quyết Private).
   - [x] a+b xong 04/12, commit a211fd1 (reviewer ĐẠT). Corpus từ dump dblp.xml.gz (API chặn bot): 18 990 tiêu đề.
   - [~] Đang chạy nền 04/12 ~09:20: `dapt-2026-12-04/run_dapt.zsh` s42→s43→s44 (nohup+caffeinate), kết quả
     `f-dapt/s<seed>/` + `run-dapt-s<seed>.out` (JSON score.py, N=60), `run-dapt.status` ghi FAILED/done.
     - [x] 04/12 11:44 xong: s42/s43/s44 đều trượt (ΔAUC +0,0002/+0,0001/+0,0004, p 0,95/0,92/0,89; ΔPriv-298 +0,0044/−0,0004/0,0000)
       → không chạy bài sớm. 3 file `2026-12-03-f-dapt-s4{2,3,4}.csv` (sha khớp score.py) nối cuối `order.tsv` (bak `…-20261204d`).
     Còn: trích dẫn DBLP + kết quả N60 trong REPORT/README (gộp lúc tổng kết).
3. [x] Learning curve F (chẩn đoán, không tăng N, không file nộp): `outer_validation.py --train-fraction` (+ test); cohort 42, train 50/70/85/100% (lấy mẫu phân tầng seed 0), FT BGE-small lại ở mỗi mức; ghi vào Research.
   - [x] `--train-fraction` + test, commit 3c89d37 (reviewer ĐẠT). Mẫu lồng nhau; F = 1 giữ prepared.json cũ.
   - [x] Chạy nền 04/12 09:55: `~/Backups/data-mining/learning-curve-2026-12-04/run_lc.zsh` (chờ `run-dapt.status` có `done`,
     rồi 0.5→0.7→0.85→1.0, FT BGE-small s42 mỗi mức) → `summary.txt`, `ALL_DONE`; lỗi → `FAILED`, `run_lc.log`.
   - [x] 04/12 14:56 xong; Research `data-mining Research 2026-12-04 — learning curve F` (còn dốc ~+0,02 AUC/gấp đôi nhãn).
Lượt: 2 (AVG3) + 3 (DAPT) = 5/9; 4 lượt để trống.

## Đợt 3 — H: đưa file Private AVG3 vào repo (duyệt 07/12) — [x] 1–5 xong, commit 801326b trên `h/avg3-repro`, reviewer Opus ĐẠT; merge ff vào main + push 07/12
Đã kiểm 07/12: file hàng `2026-12-03-f-avg3-s42.csv` (sha d1b70e2c…) = `submission.csv` của lần chạy `campaign-2026-12-03/f-avg3/s42`
(code b92dba6, env = F + `PAPER_PRIORITY_FT_BLOCK=ft_avg3`); cache BGE-small s42 của campaign trùng byte với cache đã commit.
Nhánh `h/avg3-repro`, mỗi bước chạm `high_risk_paths` → guard hỏi:
1. Thêm nguyên byte: `reports/submissions/2026-12-03-f-avg3-s42.csv`; `artifacts/title_ft_{bge_base_ft,deberta_v3_base_ft,ft_avg3}_s42.npz` (~430 KB).
2. Thêm `configs/e5-avg3.env` (EXTRA_BLOCKS=e5_large_t, FT_BLOCK=ft_avg3, giữ keep hiệu chỉnh → beta 0, keep 0.54).
3. Test tái hiện: `scripts/average_ft_caches.py` dựng lại cache avg3 từ 3 cache nguồn → so byte; `uv run --env-file configs/e5-avg3.env paper_priority`
   (reports dir tạm) → sha d1b70e2c…; thêm cấu hình `avg3` vào `tests/golden/run_goldens.sh` + `golden.ref.avg3.txt` (không sửa 7 mốc cũ).
4. Docs: README §5 (dòng 81, bảng file final), REPORT (Submission Verification, External/model citations đã có), MOC + Log vault.
5. Gate + golden 8 cấu hình → `reviewer` Opus soát diff → chủ dự án duyệt merge vào main (không push nếu chưa được duyệt).
Không đổi: code `src/`, 7 file nộp và 7 golden cũ, bộ Private trên Kaggle.

## Đợt 4 — tối ưu điểm môn và làm gọn (đề xuất 08/12; chủ dự án bảo làm tiếp 08/12)

Đường **L**. Căn cứ: Research vault `data-mining Research 2026-12-08 — rà soát phương án, dữ liệu và tuân thủ.md`.
Điểm môn A = 0,6·L (băng hạng Private) + 0,4·R (rubric báo cáo, Rules §6). Mô hình: không mở ứng viên N = 61
(phần dư không còn cấu trúc; nút thắt là ranh giới nhãn 1↔2). Không lát nào đổi dự đoán, config, file nộp hay bộ Private.

Cần chủ dự án quyết (lát 0, CHƯA có trả lời — chặn lát 4 và việc dừng runner):

- a. [x] Chủ dự án chọn dừng (08/12): runner PID 30759 + caffeinate 30761 đã dừng (SIGTERM). Lượt cuối 08/12 00:23 UTC (R53 59517254); 27 lượt quan sát, 17 file còn trong hàng không nộp. Docs ghi "đến 2026-12-14" → sửa ở lát 5.
- b. Cung cấp thành viên/MSSV/đóng góp, URL repo; cấp quyền repo cho nhóm giảng dạy (Rules §5). Bỏ điều kiện "chỉ khi top 3".
- c. Hạn và định dạng nộp báo cáo trên LMS (Markdown hay PDF).
- d. Xác nhận tên đội đúng trên Kaggle (REPORT ghi `BẢO NGUYỄN TRẦN GIA`, leaderboard hiện `Kunne Nguyen`).

Lát (mỗi lát một phiên, cổng máy → reviewer → commit; không push khi chưa duyệt):

1. [x] **S — sửa câu chữ sai lệch** (08/12, commit dbab66e trên nhánh `docs/dot4-lat1`, cổng máy xanh; merge ff vào main + push 08/12 (c221f36)): README §5 câu "Public … not used to choose the final set" cho khớp REPORT §3/§5.2.2;
   tên đội; ghi phiên bản torch/transformers đã dùng dựng cache fine-tune (đọc từ log campaign, chưa kiểm có đủ).
2. [x] **M — REPORT bám rubric** (08/12, commit c7b1bd5 trên `docs/dot4-lat2`, reviewer vòng 2 ĐẠT; merge ff vào main + push 08/12 (c221f36): tóm tắt 147 từ; thân bài 8 163 từ, 7 239 không tính §6.5; 0 đoạn > 600 ký tự; Rule 7 đầy đủ → Phụ lục C; bảng mở rộng → Table A8; `label_levels.csv` + `exclusion_oracle.csv` từ `subgroup_diagnostics.py` + test. Sổ review agent-os chưa ghi lượt soát: kiểm `agentos check review` sau khi gỡ một trong hai bản cài): thân bài theo 7 tiêu chí (mục tiêu ≤ ~7 000 từ, hiện 20 513); tóm tắt ≤ 150 từ; tách đoạn
   > 600 ký tự (57 dòng); §5.2.1 (4 678 từ) + nhật ký 60 cấu hình chuyển xuống Phụ lục, thân bài giữ bảng tổng hợp.
   Thêm (từ số đo 08/12): AUC nhãn 1 so với 2/3/4/5, oracle 1↔2, bảng băng hạng và bất định Private. Không đổi số cũ.
   Số mới phải có lệnh tái lập trong repo: mở rộng `scripts/subgroup_diagnostics.py` (+ test), không chép số từ scratchpad.
   Dàn ý (từ hiện tại → ngân sách từ): Tóm tắt 724 → 150 · §1–§4 giữ, tách đoạn dài · §5.1 1 155 → 500 · §5.2 1 451 → 500 + 1 bảng ·
   §5.2.1 4 678 → 400 + trỏ Phụ lục A · §5.2.2 2 623 → 600 (quy tắc chọn + bảng bộ final), diễn biến theo ngày → Phụ lục C mới ·
   §5.3 giữ + bảng 1↔2 · §6.5 1 132: trích dẫn giữ, kiểm chứng lượt nộp → Phụ lục. Mọi tham chiếu chéo `§x.y` trong README/MOC phải còn đúng.
3. [x] **M — README gọn** (08/12, commit c221f36 trên `docs/dot4-lat3` (tách từ lát 2), cổng máy xanh, reviewer ĐẠT + đã sửa 4 mục NÊN; sổ review agent-os vẫn chưa ghi; merge ff vào main + push 08/12 (c221f36)): đầu trang là checklist Rules §5 (input, môi trường, lệnh, validation, phần cứng); bảng 27 lượt
   quan sát → `docs/public-observations.md`; §6 chia mục ngắn; bảng script → mục REPORT dùng nó.
4. [ ] **S — metadata nộp** (sau lát 0b): điền khối Team & Submission, commit hash cuối; MOC bỏ dòng "chỉ xét khi top 3".
5. [x] **Làm sớm 08/12 (runner đã dừng)** — commit c16069d trên `docs/dot4-lat5`: golden 8/8 KHOP; clone sạch 1e05b47 tái lập 3 file Private khớp sha; REPORT Appendix E tổng kết đợt; reviewer Opus ĐẠT (0 CHẶN), đã sửa mục NÊN/NHỎ; merge ff vào main + push 08/12. Nộp LMS chờ lát 4. Nội dung gốc: tổng kết đợt quan sát vào Log + REPORT; golden 8/8; kiểm clone sạch tái lập
   3 file Private; reviewer Opus soát toàn nhánh; chủ dự án duyệt push và nộp LMS.
6. [ ] **Sau hạn nộp — làm gọn code** (`project-simplify`, không đổi hành vi, golden KHOP): gom script chỉ phục vụ thí nghiệm
   đã trượt (`ft_tapt.py`, `ft_references.py`, `fetch_dblp_titles.py`, nhánh R42/K1/e5_large trong `build_ft_title_oof.py` 568 dòng);
   tách `build_ft_title_oof.py`. Không làm trước hạn: không tăng điểm, có rủi ro lệch golden.

## R56 (N55) — chạy lại 07/12 (chủ dự án yêu cầu)

- [x] Seed 42 trượt (ΔAUC −0,0032; ΔPriv-298 +0,0006; p 0,397) → dừng; REPORT, MOC, Log đã ghi. Không nộp.
- Kết quả N60 (DAPT) và trích dẫn DBLP đã vào REPORT (phần "Còn" của Đợt 2).
