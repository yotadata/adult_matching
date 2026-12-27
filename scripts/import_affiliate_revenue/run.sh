#!/usr/bin/env bash
# 成果CSVの取り込み。`bash run.sh test` でテストを実行する
set -euo pipefail
cd "$(dirname "$0")"
image=import-affiliate-revenue

docker build -q -t "$image" . >/dev/null
if [ "${1:-}" = "test" ]; then
  docker run --rm --network none "$image" node --test import.test.mjs
  exit
fi
mkdir -p output
docker run --rm --network none \
  -v "$PWD/input:/app/input:ro" -v "$PWD/output:/app/output" \
  "$image"
