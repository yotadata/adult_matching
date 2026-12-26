# チェックアウト（worktree）ごとの値。リポジトリのルートに cd してから source する。
# Docker のコンテナ名・ネットワーク名・イメージタグに付けて、他の worktree との衝突を防ぐ。
WT_ID=$(printf '%s' "$PWD" | cksum | cut -d' ' -f1)
# worktree から実行した場合も、メインの作業ツリーを指す
MAIN_ROOT=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
