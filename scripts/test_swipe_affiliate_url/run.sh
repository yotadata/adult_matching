#!/usr/bin/env bash
# /swipe の VR・共有ボタンがアフィリエイトURLになることのテスト。DB・本番には接続しない。
set -euo pipefail
cd "$(dirname "$0")/../.."
docker build -q -t swipe-affiliate-url-test -f scripts/test_swipe_affiliate_url/Dockerfile .
docker run --rm --network none swipe-affiliate-url-test
