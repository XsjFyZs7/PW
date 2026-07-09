#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")" && pwd)"
if git -C "${SCRIPT_DIR}" rev-parse --show-toplevel >/dev/null 2>&1; then
  REPO_ROOT="$(git -C "${SCRIPT_DIR}" rev-parse --show-toplevel)"
else
  REPO_ROOT="$(realpath "${SCRIPT_DIR}/..")"
fi

CONTAINER_REPO="${CONTAINER_REPO:-${REPO_ROOT}}"

DEFAULT_IMAGE_TAG="pointworld:v1.0"
DEFAULT_IMAGE_ID="c145fb57d76c"
IMAGE="${IMAGE:-${DEFAULT_IMAGE_TAG}}"
if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
  if docker image inspect "${DEFAULT_IMAGE_ID}" >/dev/null 2>&1; then
    IMAGE="${DEFAULT_IMAGE_ID}"
  fi
fi

VIEWER_PORT="${VIEWER_PORT:-8080}"
HOST_NETWORK="${HOST_NETWORK:-1}"
PROXY_ENABLED="${PROXY_ENABLED:-1}"
PROXY_PORT="${PROXY_PORT:-17890}"
PROXY_URL="${PROXY_URL:-http://127.0.0.1:${PROXY_PORT}}"

NET_ARGS=()
PORT_ARGS=()
if [[ "${HOST_NETWORK}" == "1" ]]; then
  NET_ARGS+=(--network host)
else
  PORT_ARGS+=(-p "${VIEWER_PORT}:${VIEWER_PORT}")
fi

PROXY_ENV=()
if [[ "${PROXY_ENABLED}" == "1" ]]; then
  PROXY_ENV+=(-e "http_proxy=${PROXY_URL}" -e "https_proxy=${PROXY_URL}" -e "HTTP_PROXY=${PROXY_URL}" -e "HTTPS_PROXY=${PROXY_URL}" -e "no_proxy=localhost,127.0.0.1" -e "NO_PROXY=localhost,127.0.0.1")
fi

MODELS_PATH="${MODELS_PATH:-$(readlink -f /home/models 2>/dev/null || echo /home/models)}"
DINO_HOST_DIR="${DINO_HOST_DIR:-${MODELS_PATH}/DINOv3}"
if [[ ! -d "${DINO_HOST_DIR}" ]]; then
  echo "DINO_HOST_DIR not found: ${DINO_HOST_DIR}" >&2
  exit 1
fi
if ! ls -1 "${DINO_HOST_DIR}"/*.pth >/dev/null 2>&1; then
  echo "No .pth files found under DINO_HOST_DIR: ${DINO_HOST_DIR}" >&2
  exit 1
fi
POINTWORLD_MODELS_HOST="${POINTWORLD_MODELS_HOST:-${MODELS_PATH}/PointWorld}"
CACHE_HOST="${CACHE_HOST:-${POINTWORLD_MODELS_HOST}/.cache}"
TMP_HOST="${TMP_HOST:-${POINTWORLD_MODELS_HOST}/tmp}"

DATASETS_PATH="${DATASETS_PATH:-$(readlink -f /home/datasets 2>/dev/null || echo /home/datasets)}"
DROID_WDS_HOST="${DROID_WDS_HOST:-${DATASETS_PATH}/droid/wds}"
BEHAVIOR_WDS_HOST="${BEHAVIOR_WDS_HOST:-${DATASETS_PATH}/behavior/wds}"

MPPI_HOST_DIR="${MPPI_HOST_DIR:-$(readlink -f /home/wangyuhan/MPPI 2>/dev/null || echo /home/wangyuhan/MPPI)}"
if [[ ! -d "${MPPI_HOST_DIR}" ]]; then
  echo "MPPI_HOST_DIR not found: ${MPPI_HOST_DIR}" >&2
  exit 1
fi

CUROBO_HOST_DIR="${CUROBO_HOST_DIR:-$(readlink -f /home/wangyuhan/curobo 2>/dev/null || echo /home/wangyuhan/curobo)}"
CUROBO_ARGS=()
if [[ -d "${CUROBO_HOST_DIR}" ]]; then
  CUROBO_ARGS+=(--mount type=bind,source="${CUROBO_HOST_DIR}",target="${CUROBO_HOST_DIR}")
else
  echo "CUROBO_HOST_DIR not found (skip mount): ${CUROBO_HOST_DIR}" >&2
fi

mkdir -p "${POINTWORLD_MODELS_HOST}" "${CACHE_HOST}" "${TMP_HOST}" "${DROID_WDS_HOST}" "${BEHAVIOR_WDS_HOST}"

CMD=(bash)
if [[ $# -gt 0 ]]; then
  CMD=("$@")
fi

docker run -it --rm \
  --name pointworld_1 \
  "${NET_ARGS[@]}" \
  "${PROXY_ENV[@]}" \
  "${CUROBO_ARGS[@]}" \
  --mount type=bind,source="${REPO_ROOT}",target="${CONTAINER_REPO}" \
  --mount type=bind,source="${MPPI_HOST_DIR}",target="${MPPI_HOST_DIR}" \
  --mount type=bind,source="${DATASETS_PATH}",target="/home/datasets" \
  --mount type=bind,source="${CACHE_HOST}",target="/root/.cache" \
  --mount type=bind,source="${TMP_HOST}",target="/tmp/pointworld" \
  --mount type=bind,source="${MODELS_PATH}",target="/home/models" \
  --mount type=bind,source="${DINO_HOST_DIR}",target="${CONTAINER_REPO}/third_party/dinov3/checkpoints",readonly \
  --workdir "${CONTAINER_REPO}" \
  --shm-size=32g \
  --ipc=host \
  "${PORT_ARGS[@]}" \
  --gpus all \
  "${IMAGE}" \
  "${CMD[@]}"