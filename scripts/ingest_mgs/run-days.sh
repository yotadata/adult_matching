#!/usr/bin/env bash
# MGS を発売日 1 日ずつ本番に取り込む。日本国内の回線(手元の Mac)で実行する。
# 例: INGEST_START_DATE=2026-06-13 INGEST_END_DATE=2026-12-29 MGS_MAX_DAYS=1 bash scripts/ingest_mgs/run-days.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

IMAGE=adult-matching-ingest-mgs:latest
ENV_FILE=${INGEST_MGS_ENV_FILE:-docker/env/prd.env}
[[ -f "$ENV_FILE" ]] || { echo "Environment file not found: $ENV_FILE" >&2; exit 1; }
docker build -q -f scripts/ingest_mgs/Dockerfile -t "$IMAGE" . >/dev/null

# 直接の DB ホストは IPv6 だけなので、プーラーにつなぐ。パスワードは引数に出さない。
set -a
. "$ENV_FILE" >/dev/null
set +a
export PGHOST=${MGS_PGHOST:-aws-1-ap-northeast-1.pooler.supabase.com} PGPORT=${MGS_PGPORT:-5432}
export PGUSER=${MGS_PGUSER:-postgres.${SUPABASE_PROJECT_REF:?SUPABASE_PROJECT_REF is not set}} PGDATABASE=${PGDATABASE:-postgres}
export PGSSLMODE=require PGPASSWORD=${PGPASSWORD:?PGPASSWORD is not set}

exec docker run --rm -i \
  --env-file "$ENV_FILE" \
  -e PGHOST -e PGPORT -e PGUSER -e PGDATABASE -e PGSSLMODE -e PGPASSWORD -e PGSSLROOTCERT= \
  -e INGEST_MGS_ENV_FILE="$ENV_FILE" -e INGEST_START_DATE -e INGEST_END_DATE -e MGS_MAX_DAYS -e REQUEST_DELAY_MS \
  -v "$(pwd)":/workspace -w /workspace \
  "$IMAGE" node scripts/ingest_mgs/run-days.mjs
