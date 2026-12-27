# AGENTS.md — 性癖ラボ

このリポジトリで作業する AI エージェント向けのガイド。運用ルールは [CLAUDE.md](CLAUDE.md) と同じで、食い違う場合は `CLAUDE.md` を正とする。言語は日本語（コード内コメントも可）。

## プロダクト

18歳以上向けの作品発見サービス。スワイプ、AI推薦、作品・出演者・タグのページから、配信元へのアフィリエイト送客を行う。

- フロント: Next.js 15 + React 19 + Tailwind 3（`frontend/`）
- データ: Supabase（Postgres + pgvector、RLS、Edge Functions）
- 推薦: Two-Tower モデル（`scripts/*two_tower*`、`ml/`）
- 本番: Vercel + Supabase。定期処理は GitHub Actions

## 絶対に守ること

- このリポジトリの外のファイル・システムに触れない。
- 外部 API・URL へのリクエストは、指示された場合のみ（デバッグ・調査目的）。
- `docker/env/*.env` は読んでよいが、コミットや出力への転記をしない。秘密情報をコードに書かない。
- `ml/data/`、`ml/artifacts/` の大容量ファイルをコミットしない。
- `git push --force` と `--no-verify` を使わない。
- 画像・アセットの拡張子を変えない。
- **`main` への push（PR のマージを含む）は本番リリース**。DB マイグレーション、Edge Functions、フロントがまとめて反映される（`apprelease-release.yml`）。

## 作業の流れ

1. `docs/requirements.md` と、該当する `docs/features/` の仕様書を読む。仕様が変わるなら先に直す。
2. 最新の `main` から専用ブランチを切る（`fix/…`、`feature/…`）。1ブランチ1テーマ。長命ブランチを使い回さない。
3. タスクが1つ終わるたびに、`git status` を確認して対象ファイルだけを `git add` し、日本語のメッセージでコミットする。
4. PR を作り、マージ後にブランチを消す。

## 仕様書

| 対象 | ファイル（`docs/features/`） |
|---|---|
| キュレーター機能 | `curator_mvp.md` |
| AI推薦 | `ai_recommend.md` |
| 作品詳細の関連作品 | `related_videos.md` |
| 出演者・タグ詳細の作品一覧 | `video_listing_pages.md` |
| 女優一覧 | `performer_list.md` |
| 女優ページの回遊枠 | `performer_discovery.md` |
| 出演者の表示条件 | `performer_visibility.md` |
| 配信終了作品 | `delisted_videos.md` |
| 利用規約の要点 | `terms_highlights.md` |

ユーザー向けの用語は `docs/ui/glossary.md`、環境変数は `docs/env/`、ワークフロー命名は `docs/workflows/naming_conventions.md`。

## 配置

| パス | 内容 |
|---|---|
| `frontend/src/app/` | 画面と API ルート（App Router） |
| `frontend/src/components/`、`hooks/`、`lib/` | UI、フック、共通処理 |
| `supabase/migrations/` | DB マイグレーション |
| `supabase/functions/` | Edge Functions |
| `scripts/<name>/` | スクリプト本体 + `Dockerfile` + `run.sh` |
| `docker/` | Compose と環境変数（`env/`） |

Tailwind の設定（`tailwind.config.js`）と CSS は混在させない。

## 実行

すべて Docker で動かす。ローカルの Node / Python は使わない。

```bash
bash scripts/dev/run.sh
```

フロントは http://localhost:3002 、Supabase API は http://localhost:54331 、Studio は http://localhost:54333 。

ローカル DB にマイグレーションを当てる:

```bash
bash scripts/db_migrate/run.sh
```

`scripts/db_reset/` と `scripts/sync_remote_db/` はローカルのデータを上書き・削除するので、指示がない限り実行しない。

## worktree と Docker

全ての作業ツリーが同じ Docker を使う。

- 開発サーバーは、どの作業ツリーでも `bash scripts/dev/run.sh` で起動し、`bash scripts/dev/run.sh down` で止める。メインは全サービス（3002）、worktree はフロントだけ（3003〜3012）で、バックエンドはメインのものを使う。
- **worktree では `docker/compose.yml` を直接操作しない**。メインの作業ツリーのコンテナが worktree のコードで作り直される。
- DB は全 worktree で共有する。worktree のマイグレーションを当てると他の作業にも影響する。`scripts/db_reset/` はメインでのみ実行できる。
- テストはコンテナ名とイメージタグに `$WT_ID` が付くので、別の worktree と同時に実行できる（同じ worktree で同じテストを同時に実行しない）。テストを追加するときは `scripts/lib/worktree.sh` を読み込んで同じようにする。
- テストは終了時にコンテナ（匿名ボリュームを含む）と自分がビルドしたイメージを消す。追加するテストも `trap` で `docker rm -f -v` と `docker rmi` をする。
- 自分が起動していないコンテナを停止・削除しない。
- メインの作業ツリーは他の作業と共有している。ブランチの切り替えや `git stash` をせず、別の作業は worktree で行う。

## 確認

変更に対応するテストを実行する。下の表は使い捨ての環境と架空データを使い、本番に接続しない。いずれも `bash scripts/<name>/run.sh`。

| 変更箇所 | `<name>` |
|---|---|
| 関連作品 | `test_related_videos` |
| 配信終了の扱い | `test_delisted`（画面は `test_related_videos` も） |
| 女優一覧・読み仮名 | `test_performer_list` |
| 女優ページの回遊枠 | `test_performer_discovery` |
| 出演者・タグのページ送り | `test_video_listing` |
| サンプル再生 | `test_sample_player` |
| GA4 計測 | `test_ga4_funnel` |
| アフィリエイト計測・リンク | `test_affiliate_tracking`、`test_swipe_affiliate_url` |
| RLS・書き込み権限 | `test_public_writes` |
| 似ている人 | `test_similar_curators` |

- `frontend/` を変えた PR では、CI が本番ビルドを確認する（`frontend-pr-check.yml`）。
- 重めの PR テストは、PR に `ci:run-tests` ラベルを付けたときだけ走る。
- 実行できなかった確認は、その旨を報告する。

## DB の注意

- 新しいマイグレーションの日時は、**既存の最新ファイルより後**にする（今日の日付より先の番号が使われていることがある）。
- リモートに直接適用されうる関数は、丸ごと書き直さず、DB の現在の定義を基に変更する。
- リモートへ直接適用（ダッシュボードや `apply_migration`）した場合は、`supabase/migrations/<timestamp>_remote_only_stub.sql` を作ってコミットする。CI が自動で repair する。

## ドメインの決まりごと

- **VR 作品は出さない**（サイト上でサンプルを再生できないため）。
- **出演者は `fanza_actress_id` がある行だけ表示する**。`SECURITY DEFINER` の関数は RLS が効かないので、条件を明示する。
- **配信終了（`videos.delisted_at`）の作品は一覧・推薦から除外し、購入導線を出さない**。場所ごとの扱いは `delisted_videos.md`。
- 配信元へのリンクはアフィリエイト URL にする。
- LP に「診断」「偏愛」「AVキュレーション」の訴求を出さない。サイトの主役は未決定で、GA4 の数字で判断する。
