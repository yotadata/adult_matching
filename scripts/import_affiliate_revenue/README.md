# 成果CSVの取り込み

## 対応状況

| 事業者 | レポート | 内容 |
|---|---|---|
| MGS | 報酬別 | 日別のクリック・成果・報酬 |
| MGS | 商品別 | 成果1件ごと |
| FANZA（DMM） | 報酬別（サービス新規・ダイレクト・カテゴリ） | 日別の成果・報酬（クリックはCSVにない） |
| FANZA（DMM） | 商品別（FANZAタブ） | 期間内の商品ごとの合計（日付はない） |

## 手順

1. MGSのマイページ > MGSアフィリエイト と、DMMアフィリエイトのレポート画面で期間を選び（最大31日）、CSVをダウンロードする。
2. 下の表の名前を付けて `input/` に入れる。
3. `bash scripts/import_affiliate_revenue/run.sh` を実行する。
4. `output/` に `affiliate_daily_summary.csv`（日次集計）、`affiliate_conversions.csv`（商品別）、`import_runs.csv`（実行履歴）ができる。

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

同じ期間を取り直したときは、同じ名前で上書きしてよい。DMMのダイレクトとカテゴリは列が同じなのでファイル名で区別し、商品別は期間をファイル名から読むため、この名前の付け方を守ること（中身を取り違えても検出できない）。

## ルール

- 列構成が想定と違うCSVが1つでもあれば、何も書き出さずに失敗する。
- 日次集計のキーは `provider`・`date`・`reward_type`。同じキーは更新日時が新しいCSVで上書きする。
- 商品別は、CSVの期間に含まれる行を入れ替える。期間が一部だけ重なる場合はエラーになる。
- 別の商品別CSVの期間に完全に含まれる商品別CSVは、古い取得分として読み飛ばす。
- 空欄はレポートに値がないことを表す（0ではない）。
- `input/` と `output/` の中身はコミットしない。
- 指標の定義は [metric_definitions.csv](metric_definitions.csv)。

## 未実装

- Google Sheets への反映の自動化（手順は [looker-studio.md](../../docs/analytics/looker-studio.md)）。
- DMMの日別クリック数の取り込み（レポートトップ画面にだけ表示され、CSVがない）。
