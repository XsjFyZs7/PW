#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")" && pwd)"

MODEL_PATH="${MODEL_PATH:-/home/models/PointWorld/PointWorld_models/large-droid+behavior/model-best.pt}"
DATA_DIR="${DATA_DIR:-/home/datasets/FrankaNav/Tests/droid_wds_ep_00152_back_side}"
EVAL_NUM_BATCHES="${EVAL_NUM_BATCHES:-20}"
BATCH_SIZE="${BATCH_SIZE:-1}"

VIZ_NUM="${VIZ_NUM:-20}"
VIEWER_PORT="${VIEWER_PORT:-8080}"

DINO_SRC_DIR="${DINO_SRC_DIR:-/home/models/DINOv3}"
DINO_DST_DIR="${DINO_DST_DIR:-${REPO_ROOT}/third_party/dinov3/checkpoints}"
DINO_LINK_MODE="${DINO_LINK_MODE:-symlink}"

if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "MODEL_PATH not found: ${MODEL_PATH}" >&2
  exit 1
fi
if [[ ! -d "${DATA_DIR}" ]]; then
  echo "DATA_DIR not found: ${DATA_DIR}" >&2
  exit 1
fi

mkdir -p "${DINO_DST_DIR}"
shopt -s nullglob
DINO_DST_MATCHES=("${DINO_DST_DIR}"/dinov3_vitl16_pretrain*.pth)
if [[ ${#DINO_DST_MATCHES[@]} -eq 0 ]]; then
  DINO_SRC_MATCHES=("${DINO_SRC_DIR}"/dinov3_vitl16_pretrain*.pth)
  if [[ ${#DINO_SRC_MATCHES[@]} -eq 0 ]]; then
    echo "DINOv3 weights not found under ${DINO_DST_DIR} or ${DINO_SRC_DIR}" >&2
    exit 1
  fi
  DINO_PTH="${DINO_SRC_MATCHES[0]}"
  if [[ "${DINO_LINK_MODE}" == "copy" ]]; then
    cp -f "${DINO_PTH}" "${DINO_DST_DIR}/"
  else
    ln -sf "${DINO_PTH}" "${DINO_DST_DIR}/$(basename "${DINO_PTH}")"
  fi
fi
shopt -u nullglob

cd "${REPO_ROOT}"
python3 eval.py \
  --model_path "${MODEL_PATH}" \
  --domains=droid \
  --data_dirs "${DATA_DIR}" \
  --allow_missing_confidence_mask=true \
  --batch_size="${BATCH_SIZE}" \
  --eval_num_batches="${EVAL_NUM_BATCHES}" \
  --eval_viz_num="${VIZ_NUM}" \
  --viewer_port="${VIEWER_PORT}"