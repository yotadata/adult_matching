#!/usr/bin/env bash
# FANZA の作品ページを 20 件まで読み、メーカー品番が取れるかを試す。DB には接続しない。
#   bash scripts/fetch_fanza_codes/run.sh
# 結果は ml/data/raw/fanza_codes/ に残る。
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/worktree.sh
OUT="$PWD/ml/data/raw/fanza_codes"
mkdir -p "$OUT"
docker run --rm --init --name "fetch-fanza-codes-$WT_ID" -e LIMIT -e INTERVAL_MS \
  -v "$PWD/scripts/fetch_fanza_codes:/app:ro" -v "$OUT:/out" \
  node:24-alpine node /app/fetch.mjs
