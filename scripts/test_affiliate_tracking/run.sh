#!/usr/bin/env bash
# アフィリエイト計測のブラウザテスト。外部サイトへの通信はすべて遮断する。
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
# テスト後にイメージを残さない（再実行はビルドキャッシュが使える）
cleanup() { docker rmi affiliate-tracking-test:$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT
docker build -q -t affiliate-tracking-test:$WT_ID -f scripts/test_affiliate_tracking/Dockerfile .
docker run --rm affiliate-tracking-test:$WT_ID
