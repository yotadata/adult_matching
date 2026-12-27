#!/usr/bin/env bash
# 開発サーバーの起動。どの作業ツリーでも同じコマンドで使える。
#   メインの作業ツリー: 全サービス（フロントは http://localhost:3002）
#   worktree: フロントだけを空きポート（3003〜3012）で起動し、メインの Supabase を共有する
# 使い方: bash scripts/dev/run.sh [up の引数...] / bash scripts/dev/run.sh down
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh

export ENV_FILE="${ENV_FILE:-$MAIN_ROOT/docker/env/dev.env}"
[ -f "$ENV_FILE" ] || { echo "env ファイルがありません: $ENV_FILE" >&2; exit 1; }
# .env.local は Git 管理外で worktree に無いので、メインのものを読み込む（同じ変数は ENV_FILE が優先）
export LOCAL_ENV_FILE="$MAIN_ROOT/frontend/.env.local"
[ -f "$LOCAL_ENV_FILE" ] || LOCAL_ENV_FILE=/dev/null

if [ "$PWD" -ef "$MAIN_ROOT" ]; then
  compose=(docker compose --env-file "$ENV_FILE" -f docker/compose.yml)
  [ "${1:-}" = down ] && exec "${compose[@]}" down
  exec "${compose[@]}" up --build "$@"
fi

project="adult-matching-wt-$WT_ID"
compose=(docker compose -p "$project" --env-file "$ENV_FILE" -f docker/compose.frontend.yml)
if [ "${1:-}" = down ]; then
  FRONTEND_PORT="${FRONTEND_PORT:-3003}" exec "${compose[@]}" down
fi

if [ -z "$(docker ps -q -f name=^supabase_kong$)" ]; then
  echo "Supabase が起動していません。先にメインの作業ツリーで起動してください: $MAIN_ROOT" >&2
  exit 1
fi

# この worktree が起動中なら同じポートを使い、なければ空きを探す
if [ -z "${FRONTEND_PORT:-}" ]; then
  FRONTEND_PORT=$(docker ps -f "label=com.docker.compose.project=$project" --format '{{.Ports}}' |
    sed -n 's/.*:\([0-9]*\)->3000.*/\1/p' | head -1)
fi
if [ -z "$FRONTEND_PORT" ]; then
  for p in $(seq 3003 3012); do
    if ! lsof -nP -iTCP:"$p" -sTCP:LISTEN >/dev/null 2>&1; then FRONTEND_PORT=$p; break; fi
  done
fi
[ -n "$FRONTEND_PORT" ] || { echo "3003〜3012 に空きポートがありません" >&2; exit 1; }
export FRONTEND_PORT

echo "http://localhost:$FRONTEND_PORT （DB はメインと共有）"
exec "${compose[@]}" up --build "$@"
