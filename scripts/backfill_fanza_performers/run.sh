#!/usr/bin/env bash
# 試し実行だけを行う。書き込みの手段はない。
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/worktree.sh

ENV_FILE=${BACKFILL_ENV_FILE:-docker/env/prd.env}
[[ -f "$ENV_FILE" ]] || { echo "Environment file not found: $ENV_FILE" >&2; exit 1; }
set -a; source "$ENV_FILE"; set +a

IMAGE="adult-matching-backfill-fanza-performers:${WT_ID:-main}"
docker build -q -f scripts/ingest_fanza/Dockerfile -t "$IMAGE" scripts/ingest_fanza >/dev/null

# service role キーは渡さない
docker run --rm \
  -e NEXT_PUBLIC_SUPABASE_URL -e NEXT_PUBLIC_SUPABASE_ANON_KEY \
  -e FANZA_API_ID -e FANZA_API_AFFILIATE_ID \
  -v "$PWD":/workspace -w /workspace \
  "$IMAGE" tsx scripts/backfill_fanza_performers/index.ts
