#!/usr/bin/env bash
# 一覧3画面とスワイプのサンプル再生を架空データで確認する。本番には接続しない。
# 使い方: bash scripts/test_sample_player/run.sh（スクリーンショットは scripts/test_sample_player/.out/）
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
DIR="$PWD/scripts/test_sample_player"
NET=sample-player-test-$WT_ID
mkdir -p "$DIR/.out"
cleanup() { docker rm -f -v sp-mock-$WT_ID sp-app-$WT_ID >/dev/null 2>&1 || true; docker network rm "$NET" >/dev/null 2>&1 || true; docker rmi sample-player-app:$WT_ID sample-player-e2e:$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

docker network create "$NET" >/dev/null
docker run -d --name sp-mock-$WT_ID --network "$NET" --network-alias proxy -v "$DIR/mock.mjs:/mock.mjs:ro" node:22 node /mock.mjs >/dev/null
# アプリのイメージは接続先を http://proxy:8000 にしてビルドする
docker build -q -t sample-player-app:$WT_ID -f scripts/test_video_listing/app.Dockerfile . >/dev/null
docker build -q -t sample-player-e2e:$WT_ID -f "$DIR/e2e.Dockerfile" . >/dev/null
docker run -d --name sp-app-$WT_ID --network "$NET" --network-alias app sample-player-app:$WT_ID >/dev/null
for _ in $(seq 60); do docker exec sp-app-$WT_ID curl -sf -o /dev/null http://localhost:3000/privacy && break; sleep 1; done

docker run --rm --network "$NET" -v "$DIR/.out:/out" sample-player-e2e:$WT_ID
