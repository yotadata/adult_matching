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
if [[ -d "$RUNNER" ]]; then
  git -C "$RUNNER" checkout -q --detach origin/main
else
  git -C "$MAIN_ROOT" worktree add -q --detach "$RUNNER" origin/main
fi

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
launchctl bootstrap "$DOMAIN" "$PLIST"
echo "installed: $PLIST"
echo "log:       $MAIN_ROOT/scripts/ingest_mgs/.tmp/daily.log"
echo "errors:    $HOME/Library/Logs/$LABEL.log"
