#!/bin/bash
# Golden cho mốc báo cáo v4 và ba bài nộp, chạy tuần tự và so với tham chiếu.
#
# Dùng:  bash tests/golden/run_goldens.sh <repo> <thư mục ghi kết quả> <nhãn> [cấu hình ...]
#   cấu hình: default ft avg3 blend (bỏ trống = cả 4); ft = e5-bgeft (bài final F),
#   avg3 = e5-avg3 (bài final AVG3), blend = blend-avg3-pkgv2 (bài final)
#   <repo> phải có .venv (uv sync). default chạy không có --config, ba bản nộp đọc <repo>/configs/*.env.
#   Dữ liệu Kaggle: GOLDEN_RAW=<thư mục 3 file CSV> (bản đóng băng ~/Backups/data-mining/golden-raw,
#   khai [golden] external); bỏ trống → <repo>/data/raw/.
# Tuần tự chứ không song song: các file có khối e5 nhạy với số luồng BLAS và tải máy.
# Kết quả: <thư mục>/golden.<nhãn>.<cấu hình>.txt và golden.<nhãn>.summary.txt.
set -u
REPO="$1"; OUT="$2"; TAG="$3"; shift 3
[ "$#" -eq 0 ] && set -- default ft avg3 blend
G="$(cd "$(dirname "$0")" && pwd)"
SUMMARY="$OUT/golden.$TAG.summary.txt"
mkdir -p "$OUT"; : > "$SUMMARY"

for name in "$@"; do
  case "$name" in
    ft)    cfg="$REPO/configs/e5-bgeft.env" ;;
    avg3)  cfg="$REPO/configs/e5-avg3.env" ;;
    blend) cfg="$REPO/configs/blend-avg3-pkgv2.env" ;;
    *)     cfg="" ;;
  esac
  if [ "$name" != default ] && [ ! -f "$cfg" ]; then
    echo "$name rc=- KHONG_BIET 0s" >> "$SUMMARY"; continue
  fi
  start=$(date +%s)
  python3 -I "$G/golden.py" "$REPO" --python "$REPO/.venv/bin/python" \
    ${cfg:+--config "$cfg"} ${GOLDEN_RAW:+--raw "$GOLDEN_RAW"} \
    > "$OUT/golden.$TAG.$name.txt" 2> "$OUT/golden.$TAG.$name.err"
  rc=$?
  if [ "$rc" -eq 0 ] && diff -q "$G/golden.ref.$name.txt" "$OUT/golden.$TAG.$name.txt" > /dev/null; then verdict=KHOP; else verdict=LECH; fi
  echo "$name rc=$rc $verdict $(( $(date +%s) - start ))s" >> "$SUMMARY"
done
cat "$SUMMARY"
# Trả mã lỗi khi có cấu hình không KHOP (để dùng làm [golden] run trong .devvault.toml)
! grep -qv " KHOP " "$SUMMARY"
