#!/usr/bin/env bash
# FANZA の作品ページを 5 件まで描画して読み、メーカー品番が取れるかを試す。DB には接続しない。
#   bash scripts/fetch_fanza_codes/render.sh
# 結果は ml/data/raw/fanza_codes/ に残る。
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/worktree.sh
OUT="$PWD/ml/data/raw/fanza_codes"
mkdir -p "$OUT"
IMG="fetch-fanza-codes-render:$WT_ID"
trap 'docker rmi "$IMG" >/dev/null 2>&1 || true' EXIT
docker build -q -t "$IMG" -f scripts/fetch_fanza_codes/render.Dockerfile scripts/fetch_fanza_codes >/dev/null
docker run --rm --init --name "fetch-fanza-codes-render-$WT_ID" -e LIMIT -e INTERVAL_MS -v "$OUT:/out" "$IMG"
