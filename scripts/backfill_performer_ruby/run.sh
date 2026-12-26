#!/usr/bin/env bash
# 女優の読み仮名を取り込む。使い方: bash scripts/backfill_performer_ruby/run.sh（対象は ENV_FILE、既定は本番）
set -euo pipefail
cd "$(dirname "$0")/../.."
docker build -q -t adult-matching-backfill-ruby -f scripts/backfill_performer_ruby/Dockerfile scripts/backfill_performer_ruby >/dev/null
docker run --rm --env-file "${ENV_FILE:-docker/env/prd.env}" adult-matching-backfill-ruby
