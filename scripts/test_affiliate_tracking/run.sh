#!/usr/bin/env bash
# アフィリエイト計測のブラウザテスト。外部サイトへの通信はすべて遮断する。
set -euo pipefail
cd "$(dirname "$0")/../.."
docker build -q -t affiliate-tracking-test -f scripts/test_affiliate_tracking/Dockerfile .
docker run --rm affiliate-tracking-test
