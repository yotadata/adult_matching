#!/usr/bin/env bash
# 通信なしで単体テストを実行する
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/worktree.sh
docker run --rm --network none --name "test-fanza-codes-$WT_ID" \
  -v "$PWD/scripts/fetch_fanza_codes:/app:ro" node:24-alpine node --test /app/fetch.test.mjs
IMG="fetch-fanza-codes-render:$WT_ID"
trap 'docker rmi "$IMG" >/dev/null 2>&1 || true' EXIT
docker build -q -t "$IMG" -f scripts/fetch_fanza_codes/render.Dockerfile scripts/fetch_fanza_codes >/dev/null
docker run --rm --init --network none --name "test-fanza-render-$WT_ID" "$IMG" node --test render.test.mjs
