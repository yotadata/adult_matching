#!/usr/bin/env bash
# 公開リストのページが、存在しない場合は 404、取得に失敗した場合は 5xx を返すことを確認する。本番には接続しない。
# 使い方: bash scripts/test_public_list_errors/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR="$PWD/scripts/test_public_list_errors"
NET=public-list-errors-test
cleanup() { docker rm -f ple-api ple-app >/dev/null 2>&1 || true; docker network rm "$NET" >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

docker network create "$NET" >/dev/null
# アプリのイメージは NEXT_PUBLIC_SUPABASE_URL=http://proxy:8000 でビルドされる
docker run -d --name ple-api --network "$NET" --network-alias proxy -v "$DIR/mock-api.mjs:/mock.mjs:ro" node:24-alpine node /mock.mjs >/dev/null
docker build -q -t public-list-errors-app -f scripts/test_video_listing/app.Dockerfile . >/dev/null
docker run -d --name ple-app --network "$NET" --network-alias app public-list-errors-app >/dev/null
for _ in $(seq 60); do docker exec ple-app curl -sf -o /dev/null http://localhost:3000/privacy && break; sleep 1; done

docker run --rm --network "$NET" -v "$DIR/check.mjs:/check.mjs:ro" node:24-alpine node /check.mjs
