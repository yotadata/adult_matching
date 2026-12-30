#!/usr/bin/env bash
# MGS の毎日取り込みを、この Mac の launchd に登録する。リポジトリの中で実行する。
# 登録:   bash scripts/ingest_mgs/install-daily.sh
# 解除:   bash scripts/ingest_mgs/install-daily.sh uninstall
# 毎日 12:40(Mac の時刻)とログイン時に daily.sh を実行する。
# ~/Library/LaunchAgents に plist を書くので、運営者が自分で実行する。
set -euo pipefail

LABEL=com.seihekilab.mgs-daily
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
DOMAIN="gui/$(id -u)"
MAIN_ROOT=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
RUNNER="$MAIN_ROOT/scripts/ingest_mgs/.tmp/runner"

launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
if [[ "${1:-}" == uninstall ]]; then
  rm -f "$PLIST"
  [[ -d "$RUNNER" ]] && git -C "$MAIN_ROOT" worktree remove --force "$RUNNER"
  echo "uninstalled"
  exit 0
fi

[[ -f "$MAIN_ROOT/docker/env/prd.env" ]] || { echo "docker/env/prd.env not found in $MAIN_ROOT" >&2; exit 1; }

# 作業中のブランチに影響されないよう、実行専用の worktree を作る
git -C "$MAIN_ROOT" fetch -q origin main
git -C "$MAIN_ROOT" worktree prune
if [[ -d "$RUNNER" ]]; then
  # .git が無いと git がメインの作業ツリーを操作するので、ここで止める
  [[ -f "$RUNNER/.git" ]] || { echo "not a worktree, remove it and run again: $RUNNER" >&2; exit 1; }
  git -C "$RUNNER" checkout -q --detach origin/main
else
  git -C "$MAIN_ROOT" worktree add -q --detach "$RUNNER" origin/main
fi

[[ -f "$RUNNER/scripts/ingest_mgs/daily.sh" ]] || { echo "daily.sh is not on origin/main yet" >&2; exit 1; }

xml() { sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' <<<"$1"; }
mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"
cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>$(xml "$RUNNER/scripts/ingest_mgs/daily.sh")</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict><key>MGS_DAILY_UPDATE</key><string>1</string></dict>
  <key>StartCalendarInterval</key>
  <dict><key>Hour</key><integer>12</integer><key>Minute</key><integer>40</integer></dict>
  <key>RunAtLoad</key><true/>
  <key>StandardErrorPath</key><string>$(xml "$HOME/Library/Logs/$LABEL.log")</string>
</dict>
</plist>
EOF
LOG="$MAIN_ROOT/scripts/ingest_mgs/.tmp/daily.log"
ERRORS="$HOME/Library/Logs/$LABEL.log"
starts() { grep -c ' start$' "$LOG" 2>/dev/null || true; }
before=$(starts)
# 登録し直す場合、解除の直後は失敗することがあるので、1 回だけ試し直す
launchctl bootstrap "$DOMAIN" "$PLIST" || { sleep 5; launchctl bootstrap "$DOMAIN" "$PLIST"; }

# 登録できても macOS に拒否されると動かないので、最初の実行がログに出ることを確かめる
for _ in $(seq 1 ${MGS_INSTALL_WAIT_TRIES:-30}); do
  if [[ "$(starts)" -gt "${before:-0}" ]]; then
    echo "installed: $PLIST"
    echo "最初の取り込みが始まりました。終わると次のログに done が出ます:"
    echo "  $LOG"
    exit 0
  fi
  sleep 2
done
cat >&2 <<EOF
登録しましたが、ジョブが動きません。取り込みは実行されていません。
エラー: $ERRORS
"Operation not permitted" が出ている場合は、システム設定 > プライバシーとセキュリティ >
フルディスクアクセス に /bin/bash を追加して、このスクリプトをもう一度実行してください。
EOF
exit 1
