#!/bin/bash
# Golden cho các cấu hình có tên của data-mining: chạy tuần tự, so với tham chiếu, in KHOP/LECH.
#
# Dùng:  bash tests/golden/run_goldens.sh <repo> <thư mục ghi kết quả> <nhãn> [cấu hình ...]
#   cấu hình: default e5 e5ext e5k060 t2 ft ftk064 avg3 (bỏ trống = cả 8); ft = e5-bgeft (bài final F),
#   ftk064 = e5-bgeft-keep064 (F với keep 0.64), avg3 = e5-avg3 (bài final AVG3)
#   <repo> phải có .venv (uv sync); biến của từng cấu hình đọc từ <repo>/configs/*.env.
#   Dữ liệu Kaggle: GOLDEN_RAW=<thư mục 3 file CSV> (bản đóng băng ~/Backups/data-mining/golden-raw,
#   khai [golden] external); bỏ trống → <repo>/data/raw/.
# Tuần tự chứ không song song: các file có khối e5 nhạy với số luồng BLAS và tải máy.
# Kết quả: <thư mục>/golden.<nhãn>.<cấu hình>.txt và golden.<nhãn>.summary.txt.
set -u
REPO="$1"; OUT="$2"; TAG="$3"; shift 3
[ "$#" -eq 0 ] && set -- default e5 e5ext e5k060 t2 ft ftk064 avg3
G="$(cd "$(dirname "$0")" && pwd)"
SUMMARY="$OUT/golden.$TAG.summary.txt"
mkdir -p "$OUT"; : > "$SUMMARY"

config_file() {
  case "$1" in
    default) echo "v4.env" ;;
    e5)      echo "e5large-keep056.env" ;;
    e5ext)   echo "e5ext-keep056.env" ;;
    e5k060)  echo "e5large-keep060.env" ;;
    t2)      echo "e5-qwen4b-tuned.env" ;;
    ft)      echo "e5-bgeft.env" ;;
    ftk064)  echo "e5-bgeft-keep064.env" ;;
    avg3)    echo "e5-avg3.env" ;;
    *)       echo "" ;;
  esac
}

for name in "$@"; do
  cfg="$(config_file "$name")"
  if [ -z "$cfg" ] || [ ! -f "$REPO/configs/$cfg" ]; then
    echo "$name rc=- KHONG_BIET 0s" >> "$SUMMARY"; continue
  fi
  start=$(date +%s)
  python3 -I "$G/golden.py" "$REPO" --python "$REPO/.venv/bin/python" \
    --config "$REPO/configs/$cfg" ${GOLDEN_RAW:+--raw "$GOLDEN_RAW"} \
    > "$OUT/golden.$TAG.$name.txt" 2> "$OUT/golden.$TAG.$name.err"
  rc=$?
  if [ "$rc" -eq 0 ] && diff -q "$G/golden.ref.$name.txt" "$OUT/golden.$TAG.$name.txt" > /dev/null; then verdict=KHOP; else verdict=LECH; fi
  echo "$name rc=$rc $verdict $(( $(date +%s) - start ))s" >> "$SUMMARY"
done
cat "$SUMMARY"
# Trả mã lỗi khi có cấu hình không KHOP (để dùng làm [golden] run trong .devvault.toml)
! grep -qv " KHOP " "$SUMMARY"
