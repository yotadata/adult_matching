# CLAUDE.md — Claude Code 運用ルール

## スコープ制限

- **このリポジトリ外のファイル・システムへのアクセスは禁止。**
- 外部 API・URL へのリクエストは、明示的に指示された場合のみ許可（デバッグ・調査目的に限る）。
- `.env` ファイル（`docker/env/*.env`）は読み取り可能だが、Git にコミットしてはならない。
- `ml/data/`, `ml/artifacts/` 配下の大容量ファイルは Git にコミットしない。

## ブランチ・PR 運用

作業を始める前に **必ず専用ブランチを切る**。`feature-kamiura` などの長命ブランチを使い回さない。

```bash
git checkout main && git pull
git checkout -b fix/内容   # バグ修正
git checkout -b feature/内容  # 新機能
```

- 1ブランチ = 1テーマ。完了したらすぐ PR を作成して main にマージする。
- PR はマージ後にブランチを削除する。
- レビューしてもらうもの（コード、文書、確認対象の一覧、判断の記入欄）は、すべて PR の差分として出し、PR の URL を案内する。添付ファイルや手元のパスで代用しない。

## タスク完了時のコミット

**各タスクが完了するたびに**コミットを行う（複数タスクをまとめてコミットしない）。

手順:
1. `git status` で変更ファイルを確認する。
2. 機密ファイル（`docker/env/*.env`、`*.env`、`*.pem` など）が含まれていないことを確認する。
3. 変更内容を適切な粒度でステージング（`git add <files>`）し、コミットする。
4. コミットメッセージは日本語で、変更内容を端的に表す。

```
git commit -m "変更の要約（日本語）"
```

## 基本方針

- 言語: 日本語（コード内コメントも日本語可）。
- 実行環境: すべて Docker 前提。ローカルの Node / Python は使用しない。
- 作業前に `docs/requirements.md` を確認する（なければ作成する）。

## 機能仕様書

実装前に必ず対応する仕様書を確認すること。

| 機能 | 仕様書 |
|---|---|
| キュレーター機能 MVP | [`docs/features/curator_mvp.md`](docs/features/curator_mvp.md) |
| AI推薦 | [`docs/features/ai_recommend.md`](docs/features/ai_recommend.md) |
| 作品詳細の関連作品 | [`docs/features/related_videos.md`](docs/features/related_videos.md) |
| 女優ページの回遊枠 | [`docs/features/performer_discovery.md`](docs/features/performer_discovery.md) |
| 配信終了作品の扱い | [`docs/features/delisted_videos.md`](docs/features/delisted_videos.md) |
| 作品詳細の品番表示 | [`docs/features/product_code.md`](docs/features/product_code.md) |

## コーディングルール

- Tailwind 設定（`tailwind.config.js`）と CSS は別ファイルで管理し、混在させない。
- 画像・アセットの拡張子は勝手に変更しない。
- 機密情報は `docker/env/dev.env` などの `.env` に置き、コードにハードコードしない。

## ディレクトリ規約

| ディレクトリ | 用途 |
|---|---|
| `frontend/` | Next.js 15 + React 19 アプリ |
| `supabase/migrations/` | DBマイグレーション SQL |
| `supabase/functions/` | Edge Functions |
| `scripts/<name>/` | スクリプト本体 + Dockerfile + run.sh |
| `ml/data/` | 学習用入力データ（CSV/Parquet） |
| `ml/artifacts/` | 学習成果物（ONNX/pt） |
| `docker/env/` | 環境変数ファイル（`.env` 系） |
| `docs/` | ドキュメント |

## 実行コマンド（参考）

```bash
# 開発サーバー起動（メインは全サービス、worktree はフロントのみ）
bash scripts/dev/run.sh

# マイグレーション適用
docker compose --env-file docker/env/dev.env -f docker/compose.yml up db-migrate

# スクリプト実行例
bash scripts/<name>/run.sh
```

### worktree で作業する場合

- `docker compose -f docker/compose.yml up` を直接実行しない。メインの作業ツリーのコンテナが、worktree のコードで作り直される。`scripts/dev/run.sh` を使う。
- DB は全 worktree で共有する。worktree で追加したマイグレーションを当てると、他の作業にも影響する。
- テストスクリプトは `scripts/lib/worktree.sh` を読み込み、コンテナ名・ネットワーク名・イメージタグに `$WT_ID` を付ける。新しく追加するときも同じにする。

## Supabase マイグレーション運用

### リモートのみ適用されたマイグレーションの扱い

Supabase ダッシュボードや MCP (`apply_migration`) でリモートに直接適用したマイグレーションは、ローカルの `supabase/migrations/` に存在しないため `db push` がエラーになる。**必ず以下の手順をセットで行う。**

#### 毎回やること（リモート直接適用のたびに）

**stub ファイルを作成してコミットするだけでよい。** CI が自動で repair する。

```bash
echo "-- Remote-only migration stub (applied directly to remote)" \
  > supabase/migrations/<timestamp>_remote_only_stub.sql
git add supabase/migrations/<timestamp>_remote_only_stub.sql
git commit -m "fix: リモート直接適用マイグレーション <timestamp> のstub追加"
```

CI（`apprelease-release.yml` / `cicd-deploy-db.yml`）は `*_remote_only_stub.sql` ファイルを自動検出して `repair --status reverted` を実行するため、**YAML を手動編集する必要はない。**

#### なぜ必要か

`supabase db push --include-all` は、リモートの migration 履歴テーブルにあってローカルに存在しないバージョンがあるとエラーになる。`repair --status reverted` でそのバージョンを「取り消し済み」として扱わせることで回避できる。stub ファイルはローカルの tracking 記録として残す。

## pstack

[pstack](https://github.com/cursor/plugins/tree/main/pstack)（MIT）を `.claude/settings.json` でこのリポジトリ向けに有効にしている。コマンドは `/pstack:poteto-mode` のように `pstack:` が付く。

- **インストール（端末ごとに一度）**: `claude plugin install pstack@cursor-plugins --scope project`
- pstack の手順と CLAUDE.md が食い違う場合は、CLAUDE.md を正とする。
- **PR のマージは、ユーザーが指示した場合のみ**（`shipping`、`autopilot-full` などの手順も同じ。`main` へのマージは本番リリースになる）。
- `/pstack:setup-pstack` はリポジトリ外（`~/.claude/rules/`）に書き込むため、エージェントからは実行しない。モデルを変えたい場合は利用者が自分で実行する。

## 禁止事項

- `--no-verify` によるフックのスキップ。
- `git push --force`（明示的指示がない限り）。
- `docker/env/*.env` のコミット。
- このリポジトリ外のパスへの書き込み。
