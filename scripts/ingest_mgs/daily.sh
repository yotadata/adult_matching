#!/usr/bin/env bash
# MGS の新作を毎日取り込む。手元の Mac で launchd から実行する(install-daily.sh で登録する)。
# 専用の worktree を origin/main にそろえてから、昨日(JST)までの未取り込みの日を run-days.sh に渡す。
# ログ: <メインの作業ツリー>/scripts/ingest_mgs/.tmp/daily.log
set -euo pipefail

# 実行中に checkout でこのファイルが書き換わるので、全体を読み込んでから実行する
main() {
  export PATH="$PATH:/usr/local/bin:/opt/homebrew/bin"
  cd "$(dirname "${BASH_SOURCE[0]}")/../.."
  source scripts/lib/worktree.sh
  local state="$MAIN_ROOT/scripts/ingest_mgs/.tmp"
  mkdir -p "$state"
  exec >>"$state/daily.log" 2>&1
  echo "== $(date '+%F %T') start"

  # daily.sh どうしが重ならないようにする(run-days.sh を直接実行した場合は対象外)。前の実行が残したロックは、プロセスが無ければ外す
  local lock="$state/daily.lock"
  if ! mkdir "$lock" 2>/dev/null; then
    if kill -0 "$(cat "$lock/pid" 2>/dev/null)" 2>/dev/null; then echo "already running"; return 0; fi
    rm -rf "$lock"; mkdir "$lock"
  fi
  echo $$ > "$lock/pid"
  trap "rm -rf '$lock'" EXIT
  trap 'notify "MGS の取り込みが失敗しました。daily.log を確認してください"' ERR

  # 開始日より前の抜けは、この仕組みの対象にしない
  local start=${MGS_DAILY_START:-2026-12-30} end
  end=$(TZ=Asia/Tokyo date -v-1d +%F)
  if [[ "$start" > "$end" ]]; then echo "nothing to do"; return 0; fi

  # 専用の worktree だけを main にそろえる。取得できないときは手元のコードで続ける
  # (.git がファイルでない場所で checkout すると、メインの作業ツリーが切り替わる)
  if [[ "${MGS_DAILY_UPDATE:-}" == 1 && -f .git ]]; then
    # 通信が止まったまま残ると次の回が始まらないので、低速が 60 秒続いたら打ち切る
    if git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=60 fetch -q https://github.com/yotadata/adult_matching.git main; then
      git checkout -q --detach FETCH_HEAD
    else
      echo "could not update the code; using the current checkout"
      notify "コードを更新できなかったため、手元の版で取り込みます"
    fi
  fi
  echo "code $(git rev-parse --short HEAD), range $start..$end"

  if ! docker info >/dev/null 2>&1; then
    open -ga Docker
    local i
    for i in $(seq 1 ${MGS_DAILY_DOCKER_TRIES:-36}); do
      sleep 5
      docker info >/dev/null 2>&1 && break
    done
    docker info >/dev/null
  fi

  INGEST_MGS_ENV_FILE="${INGEST_MGS_ENV_FILE:-$MAIN_ROOT/docker/env/prd.env}" \
    INGEST_START_DATE="$start" INGEST_END_DATE="$end" \
    MGS_MAX_DAYS="${MGS_MAX_DAYS:-7}" REQUEST_DELAY_MS="${REQUEST_DELAY_MS:-1500}" \
    bash scripts/ingest_mgs/run-days.sh
  echo "== $(date '+%F %T') done"
}

notify() {
  osascript -e "display notification \"$1\" with title \"性癖ラボ\"" >/dev/null 2>&1 || true
}

main "$@"; exit
