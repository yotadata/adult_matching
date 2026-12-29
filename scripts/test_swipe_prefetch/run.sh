#!/usr/bin/env bash
# /swipe が残りの少ないうちに次の作品を取得することを、架空データで確認する。本番には接続しない。
# 使い方: bash scripts/test_swipe_prefetch/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
DIR="$PWD/scripts/test_swipe_prefetch"
NET=swipe-prefetch-test-$WT_ID
cleanup() { docker rm -f -v spf-mock-$WT_ID spf-app-$WT_ID >/dev/null 2>&1 || true; docker network rm "$NET" >/dev/null 2>&1 || true; docker rmi swipe-prefetch-app:$WT_ID swipe-prefetch-e2e:$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

docker network create "$NET" >/dev/null
docker run -d --name spf-mock-$WT_ID --network "$NET" --network-alias proxy -v "$DIR/mock.mjs:/mock.mjs:ro" node:22 node /mock.mjs >/dev/null
# アプリのイメージは接続先を http://proxy:8000 にしてビルドする
docker build -q -t swipe-prefetch-app:$WT_ID -f scripts/test_video_listing/app.Dockerfile . >/dev/null
docker build -q -t swipe-prefetch-e2e:$WT_ID -f "$DIR/e2e.Dockerfile" . >/dev/null
docker run -d --name spf-app-$WT_ID --network "$NET" --network-alias app swipe-prefetch-app:$WT_ID >/dev/null
for _ in $(seq 60); do docker exec spf-app-$WT_ID curl -sf -o /dev/null http://localhost:3000/privacy && break; sleep 1; done

docker run --rm --network "$NET" swipe-prefetch-e2e:$WT_ID
