# Looker Studio（データポータル）レポート

- レポート名: 性癖ラボ 収益分析（非公開）
- URL: https://datastudio.google.com/u/0/reporting/9f513d72-d182-43b1-969a-368505901ff9
- 共有設定: 制限付き（オーナーのみ。2026-12-25 に確認）
- 費用: 無料枠のみ

## データソース

| 名前 | 内容 |
|---|---|
| `seiheki_lab` | GA4 プロパティ 505974049 |
| `Search Console sc-domain:seihekilab.com` | URL インプレッション（ウェブ） |
| `性癖ラボ 成果日次（非公開）` の `affiliate_daily_summary` | [Google スプレッドシート](https://docs.google.com/spreadsheets/d/1VY2zcjXujdWL-oUoudDCvDpXMYN0eRzAaTJMB0Sqflg/edit)（制限付き）。日次集計のみで、商品別データは入れない |

## ページ構成

ページ名は未設定（「無題のページ」のまま）。

| ページ | 内容 |
|---|---|
| 1（SEO） | クリック数の推移、ランディングページ別クリック数、検索クエリ別の表示回数・CTR・掲載順位・クリック数 |
| 2（流入） | 参照元/メディア別のセッションとエンゲージメント率、参照元/メディア × イベント名のピボット |
| 3（導線） | `affiliate_provider` × `placement_id` × イベント名のピボット |
| 4（収益） | 報酬の合計、事業者 × 報酬の種類の成果件数と報酬、日ごとの報酬 |

- 期間フィルターは全ページ共通（初期値は自動期間）。
- ページ 2 下段とページ 3 のピボットは、フィルタ `affiliate_events`（`affiliate_impression|affiliate_click|fanza_link_click`）を使う。

## 数値の照合（2026-12-25）

| 指標 | レポート | 元の画面 |
|---|---|---|
| 検索クリック数 | 2,043 | Search Console 2,040（11/27〜12/23） |
| google / organic のセッション | 3,089 | GA4 3,096（11/27〜12/24） |

Search Console の画面には 12/24 の速報値（合計 2,300）が表示されるが、レポートには未反映。

## 収益データの更新

1. [成果CSVの取り込み](../../scripts/import_affiliate_revenue/README.md)を実行する。
2. `output/affiliate_daily_summary.csv` の内容で、スプレッドシートのタブ全体を置き換える（手作業）。

2026-12-25 時点の値（12/1〜12/25、発生ベース）: 成果 11 件、報酬 8,008 円（FANZA 7,216 円、MGS 792 円）。取り込み出力と一致。

## 制約

- 収益データは手作業で更新する。自動では増えない。
- FANZA の日別クリック数は CSV にないため、EPC は出していない。
- 報酬は発生ベースで、確定額ではない。
- Affiliate CTR の計算フィールドはない。表示数とクリック数を並べて手計算する。
- 参照元 × 配置の組み合わせは見られない。
- `affiliate_impression` / `affiliate_click` は作成時点でレポートに未反映。ページ 3 は全行が `(not set)` で、旧イベント `fanza_link_click` だけが出ている。反映後に再確認する。
- カスタムディメンションは登録前のイベントに遡って適用されない。
- 本番確認で発生させた表示 1 件・クリック 1 件のテストデータが含まれる。
- GA4 のタイムゾーンは America/Los_Angeles。Search Console も太平洋時間だが、指標の定義が違うので同じ日付でも数値は結合しない。
- 未作成: 概要・データ品質のページ、流入元・デバイス・ページ種別・事業者のフィルター。

## CTR の表（2026-12-25 追加）

| ページ | ブレンド | 結合キー |
|---|---|---|
| 2（流入元） | `ctr_by_source` | セッションの参照元 / メディア |
| 3（導線） | `ctr_by_placement` | `affiliate_provider`, `placement_id` |

どちらも左が `affiliate_impression`、右が `affiliate_click` の左外部結合。`CTR = SUM(clicks_site)/SUM(impressions)`（データ型は %）。表示が0でクリックだけある行は出ない。ブレンドのフィルターの値は、候補から選んで確定しないと空のまま保存される。
