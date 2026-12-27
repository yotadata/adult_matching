#!/usr/bin/env bash
# supabase/migrations/*_remote_only_stub.sql のタイムスタンプを抽出し、
# 両デプロイワークフローの repair リストを自動同期する。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

python3 "$REPO_ROOT/scripts/db_sync_repair_list.py" "$REPO_ROOT"
