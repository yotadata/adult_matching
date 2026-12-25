# 計測イベント仕様と KPI 定義（measurement_version = 1）

実装: `frontend/src/components/AffiliateTracker.tsx`, `frontend/src/lib/affiliateLinks.ts`
テスト: `bash scripts/test_affiliate_tracking/run.sh`

## イベント

| イベント | 発火条件 | パラメータ |
|---|---|---|
| `affiliate_impression` | ID 付き導線が 50% 以上画面に入る。同一パス内で同じ導線は 1 回 | 下記の共通項目 |
| `affiliate_click` | ID 付き導線の左クリック・タップ・中クリック | 共通項目 |
| `untracked_store_click` | ID なしのストア直リンクのクリック | 共通項目 |
| `select_item` | 作品・出演者ページへの内部リンクのクリック | `page_type`, `item_type` |
| `search` | `/explore` で検索語か条件を指定して 1.5 秒経過 | `has_keyword`, `filter_count` |

共通項目: `affiliate_provider`(fanza/mgs), `page_type`(video/performer/search/list/other), `placement_id`, `link_id`(al_redirect/mgs_product/direct), `measurement_version`

新しい導線を足すときは、リンクか親要素に `data-aff-placement="..."` を付ける。付け忘れると `unknown` になる。

既存の `fanza_link_click` と `liked_list_product_click` は過去データと比較するため残している。`affiliate_click` と合算しない。

## 制約

- 長押しメニューから開く操作、サンプル動画 iframe 内のクリックは数えられない。
- 広告ブロッカーが GA4 を止める利用者は数に入らない。
- 重なって隠れたカードも画面内なら表示に数える場合がある。
- ボタンでモーダルを開く操作は `select_item` に含まない。

## GA4 で登録するカスタムディメンション（イベントスコープ）

`affiliate_provider`, `page_type`, `placement_id`, `link_id`。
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
