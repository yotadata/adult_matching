# 計測イベント仕様と KPI 定義（measurement_version = 1）

実装: `frontend/src/lib/analytics.ts`, `frontend/src/components/AffiliateTracker.tsx`, `frontend/src/lib/affiliateLinks.ts`
テスト: `bash scripts/test_affiliate_tracking/run.sh`, `bash scripts/test_ga4_funnel/run.sh`
分析手順: [ga4-funnel-retention.md](ga4-funnel-retention.md)
事業KPIと施策の関係: [事業KPIツリー](../strategy/business_kpi_tree.md)

## イベント

| イベント | 発火条件 | パラメータ |
|---|---|---|
| `affiliate_impression` | ID 付き導線が 50% 以上画面に入る。同一パス内で同じ導線は 1 回 | 下記の共通項目 |
| `affiliate_click` | ID 付き導線の左クリック・タップ・中クリック | 共通項目 |
| `untracked_store_click` | ID なしのストア直リンクのクリック | 共通項目 |
| `select_item` | 作品・出演者・ジャンルのページへの内部リンクのクリック（サイト内遷移の指標はこれを使う） | `page_type`, `item_type`(video/performer/tag), `placement_id`（指定がある導線のみ） |
| `recommendation_view` | 推薦枠が 25% 以上画面に入る。同一パス内で枠ごとに 1 回 | `page_type`, `placement_id`, `algorithm` |
| `recommendation_click` | 推薦枠内の作品リンクの左クリック・タップ・中クリック | `page_type`, `placement_id`, `algorithm`, `position`, `destination_type` |
| `search` | `/explore` で検索語か条件を指定して 1.5 秒経過 | `has_keyword`, `filter_count` |
| `page_view` | GA4 の自動送信（初回と画面内遷移） | 自動 |
| `view_item` | 作品詳細ページ、grid・explore・公開リストの詳細モーダルの表示 | `view_surface`(page/modal), `items`（`item_id`=`video` 固定、`item_category`=fanza/mgs/unknown） |
| `sign_up` | 新規登録の成功 | `method` |
| `login` | ログインフォームでの成功（セッション復元では送らない） | `method` |
| `list_create` | 公開ページでのリスト作成の成功 | なし |
| `list_item_add` | 作品のリスト追加の成功 | なし |
| `favorite_add` | ログイン中の「いいね」の保存成功 | `favorite_source`(swipe/grid/explore) |

`recommendation_click` は `select_item` と同じ操作を推薦枠に限って送るもの。合算しない。作品ページの推薦枠の `placement_id` は `related_series` / `related_performer` / `related_performer_tag` / `related_maker` / `related_genre` / `related_similar`。各枠の「もっと見る」は `placement_id` に `_all` を付けた `select_item` で、`recommendation_click` には含めない。ジャンルへのリンクは 2026-12-25 の変更より前は `select_item` に含まれないので、前後の件数を比べるときは `item_type` で分ける。

全イベントに `page_type` と `login_status`(logged_in/anonymous) が付く。

アフィリエイト系の項目: `affiliate_provider`(fanza/mgs), `placement_id`, `click_location`(`placement_id` と同じ値。既存の集計は `placement_id` を使う), `link_id`(al_redirect/mgs_product/direct), `measurement_version`

`page_type`: home/grid/swipe/video/performer/performer_tag/tag/maker/series/search/list/user_list/quiz/other。2026-12-25 の変更より前は home/grid/swipe/tag/user_list/quiz が `other` だった。

`performer_tag` は `/performers/{女優ID}/tags/{タグID}` のページ（末尾スラッシュ・クエリの有無を問わない）。従来は `performer` として計測していたため、変更の本番反映前後で `performer` の件数を直接比較しない。既存の `page_type` を使い、ID やタグ名を追加送信しない。`item_type` と `destination_type` の分類は変更しない。

新しい導線を足すときは、リンクか親要素に `data-aff-placement="..."` を付ける。付け忘れると `unknown` になる。

既存の `fanza_link_click` と `liked_list_product_click` は過去データと比較するため残している。`affiliate_click` と合算しない。

## User-ID と送信内容の扱い

- ログイン中は Supabase Auth のユーザー UUID を `user_id` にする。未ログインで開いた画面では設定せず、ログアウト時は `null` にする。
- 認証状態が分かるまで GA4 の設定（`gtag config`）もイベント送信もしない。
- 運営者（`user_profiles.is_admin`）にはユーザープロパティ `is_operator=true` を付ける。
- ページタイトルは `性癖ラボ | <page_type>` に置き換える。`/u/<ユーザーID>` は `/u/_` にし、`q`, `list_title`, `add_to_list`, `return_url` は URL から除く。
- `video_id`, `external_id`, `type`, `gender` は `trackEvent` が取り除く。新しい機微な項目を足すときは `SENSITIVE_PARAMS` に加える。

## GA4 の画面設定で決まる送信（コードでは止められない）

拡張計測の「離脱クリック」は `click` イベントにリンク先 URL を付けるため、2026-12-25 にオフにした（データ ストリーム → 拡張計測）。FANZA / MGS 以外の外部リンクのクリックは計測しない。サイト側の `affiliate_click` は影響を受けない。

## 制約

- 長押しメニューから開く操作、サンプル動画 iframe 内のクリックは数えられない。
- 広告ブロッカーが GA4 を止める利用者は数に入らない。
- 重なって隠れたカードも画面内なら表示に数える場合がある。
- ボタンでモーダルを開く操作は `select_item` に含まない。

## GA4 で登録するカスタムディメンション（イベントスコープ）

登録済み: `affiliate_provider`, `page_type`, `placement_id`, `link_id`。
追加で必要: `login_status`, `view_surface`, `favorite_source`, `algorithm`, `position`, `destination_type`, `item_type`（イベント）、`is_operator`（ユーザー）。
登録前のデータは遡って集計できないため、デプロイ前に登録する。

## KPI 定義

| 指標 | 定義 | ソース |
|---|---|---|
| Affiliate CTR | `affiliate_click` 数 / `affiliate_impression` 数（イベント単位） | GA4 |
| ページビューあたりクリック | `affiliate_click` 数 / `page_view` 数。CTR とは呼ばない | GA4 |
| EPC | 確定報酬額 / `affiliate_click` 数（分母はサイト側計測） | Sheets + GA4 |
| 参考 CVR | 確定成果数 / `affiliate_click` 数。個別の紐付けはしていない期間集計 | Sheets + GA4 |
| 発生報酬 / 確定報酬 / キャンセル | ASP レポートの区分ごと。合算しない | ASP |

日付基準は GA4 がプロパティのタイムゾーン、Search Console が米国太平洋時間、ASP は日本時間（レポート仕様を取り込み時に確認）。日付基準が違うデータは結合せず、並べて表示する。
