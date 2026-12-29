#!/usr/bin/env bash
# 配信終了の確認。使い方: bash scripts/check_delisted/run.sh [envファイル]
# 反映するときは DELIST_APPLY=1 を付ける
set -euo pipefail
cd "$(dirname "$0")/../.."
docker build -q -t check-delisted -f scripts/check_delisted/Dockerfile . >/dev/null
docker run --rm --env-file "${1:-docker/env/dev.env}" \
  -e DELIST_APPLY="${DELIST_APPLY:-0}" -e CHECK_LIMIT="${CHECK_LIMIT:-1000}" -e CHECK_BATCHES="${CHECK_BATCHES:-5}" -e MAX_MISS_RATIO="${MAX_MISS_RATIO:-0.2}" \
  check-delisted
