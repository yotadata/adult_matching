#!/usr/bin/env bash
# /swipe の VR・共有ボタンがアフィリエイトURLになることのテスト。DB・本番には接続しない。
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
# テスト後にイメージを残さない（再実行はビルドキャッシュが使える）
cleanup() { docker rmi swipe-affiliate-url-test:$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT
docker build -q -t swipe-affiliate-url-test:$WT_ID -f scripts/test_swipe_affiliate_url/Dockerfile .
docker run --rm --network none swipe-affiliate-url-test:$WT_ID
