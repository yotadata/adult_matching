# 成果CSVの取り込み

## 対応状況

| 事業者 | レポート | 状態 |
|---|---|---|
| MGS | 報酬別レポート（日別） | 対応 |
| MGS | 商品別レポート | 未対応（実ファイル未入手） |
| FANZA（DMM） | 商品別・報酬別レポート | 未対応（実ファイル未入手） |

## 手順

1. MGSのマイページ > MGSアフィリエイト で期間を選び（最大31日）、「報酬別レポート CSVダウンロード」を押す。
2. CSVを `input/` に入れる。
3. `bash scripts/import_affiliate_revenue/run.sh` を実行する。
4. `output/affiliate_daily_summary.csv`（日次集計）と `output/import_runs.csv`（実行履歴）ができる。

テストは `bash scripts/import_affiliate_revenue/run.sh test`。

## ファイル名

`<事業者>_<レポート>_<開始日>-<終了日>.csv`（日付は `YYYYMMDD`、期間はレポート画面で選んだもの）

| レポート | ファイル名の例 |
|---|---|
| DMM 商品別（FANZAタブ） | `dmm_product_20261201-20261225.csv` |
| DMM 報酬別（サービス新規） | `dmm_reward-service_20261201-20261225.csv` |
| DMM 報酬別（ダイレクト） | `dmm_reward-direct_20261201-20261225.csv` |
| DMM 報酬別（カテゴリ） | `dmm_reward-category_20261201-20261225.csv` |
| MGS 報酬別 | `mgs_reward_20261201-20261225.csv` |
| MGS 商品別 | `mgs_product_20261201-20261225.csv` |

同じ期間を取り直したときは、同じ名前で上書きしてよい。レポートの種類は列の見出しで判定するので、名前を間違えても取り込み結果は変わらない。

## ルール

- 列構成が想定と違うCSVが1つでもあれば、何も書き出さずに失敗する。
- キーは `provider` と `date`。同じ日は更新日時が新しいCSVで上書きする。
- `input/` と `output/` の中身はコミットしない。
- 指標の定義は [metric_definitions.csv](metric_definitions.csv)。

## 未実装

- Google Sheets への反映と、データポータルへの接続。
- 成果1件ごとの `affiliate_conversions`（商品別CSVが必要）。
