#!/bin/bash
# Train 27 mô hình Package V2 từ đầu, tuần tự (~11 giờ trên Apple M1 Pro). Chạy từ gốc repo:
#   bash scripts/package_v2/train_all.sh
# Bước đã xong (logs/<bước>.done) thì bỏ qua, nên chạy lại để tiếp tục. torch, LightGBM, CatBoost không thuộc phụ
# thuộc của project: môi trường uv tạm, đúng phiên bản đã dùng cho artifacts/pkg_v2_preds.npz.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LOGS="${PAPER_PRIORITY_ARTIFACTS_DIR:-artifacts}/package_v2/logs"
mkdir -p "$LOGS"
export PYTHONPATH="$HERE/../../src" USE_KERNELS=0

run() {
  uv run --no-project --python 3.12 --with numpy==2.4.6 --with pandas==3.1.2 --with scipy==1.17.1 \
    --with scikit-learn==1.9.1 --with pydantic-settings==2.16.3 --with requests==2.34.2 --with mlxtend==0.25.0 \
    --with lightgbm==4.7.0 --with xgboost==3.2.0 --with catboost==1.2.10 --with torch==2.15.0 \
    --with transformers==5.27.0 --with sentencepiece==0.2.3 --with protobuf==7.36.2 python "$HERE/$1.py" "${@:2}"
}

step() {
  local name="${1}${2:+_$2}"
  [ -f "$LOGS/$name.done" ] && return 0
  echo "$(date '+%F %T') $name"
  run "$@" > "$LOGS/$name.log" 2>&1 || { echo "$name failed: $LOGS/$name.log" >&2; return 1; }
  touch "$LOGS/$name.done"
}

step enrich_openalex
step linear_models title
step linear_models enriched
step boosting title
step embeddings
step boosting hybrid
for model in specter2_title scibert_title specter2_context specter2_full scibert_full bge_large_title \
  e5_large_title uae_large_title bge_large_context e5_large_context; do
  step finetune "$model"
done
