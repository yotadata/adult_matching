# メーカー・シリーズのページ

設計: [03_page_architecture.md](../seo/03_page_architecture.md)、対象の選定: [pilot_candidates.md](../seo/pilot/pilot_candidates.md)

| URL | 内容 |
|---|---|
| `/makers`、`/series` | 公開中の対象の一覧（収録数の多い順）。公開中がなければ 404 |
| `/makers/[id]`、`/series/[id]` | 作品一覧（発売日の新しい順 24 件）、収録数、発売期間、情報源、更新日、関連 |

- 公開するのは `catalog_entities.status = 'published'` だけ。未公開と存在しない ID は 404、DB の失敗は 5xx。
- 2 ページ目以降は `noindex, follow`。`?page=1` は 308、範囲外は 404。
- 作品ページのメーカー名・シリーズ名は、公開中の対象があるときだけリンクにする。
- 集計は毎日 JST 4:40 の `refresh_catalog()`。配信終了、VR、`FANZA_ANIME` は数えない。
- GA4 のページ種別は `maker`、`series`。

## サイトマップ

公開中の対象を `makers`、`series` として出す（`lastmod` は一覧が変わった日）。反映は日次の生成なので最大 1 日遅れる。全件を `hidden` に戻すと件数の減少ガードで生成が止まるため、`allow_decrease=makers,series` を指定して手動実行する。

## 公開の手順

1. `selected.csv`（除外していない対象）を `scripts/load_catalog/run.sh` で draft として入れる。
2. 一覧と件数、応答時間を確認する。
3. `PUBLISH=1` で公開する。戻すときは `status` を `hidden` にする。

## 未実装

- トップと「さがす」のタブからの導線。公開する対象が決まってから足す。
- 別名の対応表と統合先への 308。

## テスト

`bash scripts/test_catalog/run.sh`（DB）、`bash scripts/test_catalog/e2e.sh`（ページ）
