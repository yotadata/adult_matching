#!/usr/bin/env bash
# GA4 ファネル計測のブラウザテスト。偽の Supabase と本番ビルドのアプリを使う。
# 実行中はネットワークを切るので、GA4 にも本番 DB にも何も届かない。
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
# テスト後にイメージを残さない（再実行はビルドキャッシュが使える）
cleanup() { docker rmi ga4-funnel-test:$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT
docker build -q -t ga4-funnel-test:$WT_ID -f scripts/test_ga4_funnel/Dockerfile .
docker run --rm --network none ga4-funnel-test:$WT_ID
