#!/usr/bin/env bash
# 品番の表示の条件を確認する。DB の権限は scripts/test_migrations で確認する。
# 使い方: bash scripts/test_product_codes/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
docker run --rm -v "$PWD:/app:ro" -w /app node:24-alpine node --test scripts/test_product_codes/productCode.test.mjs scripts/test_product_codes/videoSeo.test.mjs
