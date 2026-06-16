# FC2データソース追加 調査レポート

調査日: 2026-06-16

## 背景

`docs/features/curator_mvp.md` でキュレータープロフィールに `affiliate_fc2_id` カラムが用意されており、`docs/ml/data_generation_spec.md` でも将来 `source = 'fc2'` を見込んだ正規化規則がドラフトされている。本ドキュメントは実装前の技術的な事前調査の結果をまとめたもの。

## 既存スクレイパーのアーキテクチャ（参考）

- **FANZA** (`scripts/ingest_fanza/`): 公式アフィリエイトAPI（DMM Affiliate API）を利用。`sampleMovieURL` がレスポンスに含まれ、サンプル動画URLの取得は堅牢。
- **MGS** (`scripts/ingest_mgs/`): 公式APIなし。HTMLスクレイピング（axios+cheerio）で詳細ページの `data-pid` を取得し、非公開エンドポイント `sampleRespons.php?pid=...` を呼んでサンプル動画URLを構築する実装。サイト構造変更に弱い。

## FC2の構造（実機検証結果）

検証対象: `video.fc2.com/a/content/20260616YtbTkYks` → `adult.contents.fc2.com/article/4691840/`

FC2には2種類のページが存在し、構成は2段階。

1. **`video.fc2.com`（無料投稿動画コーナー）**: 個人ユーザーが宣伝目的で投稿する無料のダイジェスト動画。`/a/exlink.php?uri=...` 経由で本編の有料商品ページへ誘導するリンクを持つ。データソースとしては不安定（投稿者依存、削除されやすい）。
2. **`adult.contents.fc2.com/article/<id>/`（FC2コンテンツマーケットの商品ページ）**: 実際の購入対象。確認できた構造:
   - 商品ID: 数値（例 `4691840`）。カートURLは `/cart.php?mode=input&id=<id>`
   - 価格: ポイント制（例 `1900pt`）。円換算ロジックが別途必要
   - 出品者: 個人ハンドル名（例 `Kerberos`、`/users/kerberos/`）。AV女優名のような「出演者」情報ではない
   - タグ: `/search/?tag=` 形式で構造化されており取得可能
   - サンプル動画: **静的HTMLには直リンクなし**。JS経由で非同期に動的読み込みされる（MGSの `sampleRespons.php` 同様、非公開のAJAXエンドポイントを特定する必要がある）
   - JSON-LD / Schema.org: なし

## アフィリエイト機構

- 公式の商品検索・商品データAPIは存在しない（FC2ライブ用APIはあるが商品検索には使えない）
- アフィリエイト管理画面に「商品を探す」「タグを取得する」機能があり、URLに `affuid=` パラメータを付与するリンク生成が基本機能
- 報酬モデルは **動画（コンテンツ）単位の都度購入・都度成果報酬**。FANZA/MGSと同じ「1動画=1リンク=1成果」の構造で、`videos`テーブルの設計（`product_url`経由）とそのまま整合する
- 商品データの構造化フィード提供は確認できず、商品データ収集は基本的にスクレイピング前提

## 既存スキーマとの整合性の注意点

- `videos_source_distribution_code_maker_code_key`（unique制約）: FC2は `distribution_code` / `maker_code` に相当する識別子がなく両方NULLになる想定。PostgreSQLはNULL同士を不等価とみなすため制約違反にはならないが、重複防止の実効性は失われる
- `videos_feed_eligible_idx`: `has_performer = true OR source IN ('FANZA_AMATEUR', 'mgs')` という例外リスト方式の条件。FC2は出演者情報を構造的に持たないため、MGS/FANZA_AMATEUR同様に `source = 'fc2'` を例外として追加する設計判断が必要
- `external_id` 命名規則: `data_generation_spec.md` のドラフトは `fc2:<id>`、既存MGS実装は `mgs_<id>`。表記ゆれがあるため実装前に統一が必要
- 価格: ポイント制のため円換算ロジック（レートと更新日時の記録）が必要

## 未解決の課題

- サンプル動画の実際の配信エンドポイント（AJAX呼び出し先）は静的HTML取得だけでは特定できなかった。ブラウザの開発者ツールでのネットワークキャプチャ等、動的検証が必要
- アフィリエイト管理画面の「タグを取得する」機能で生成される埋め込みタグの中身（サンプル動画を含むウィジェットか、単純なリンクか）も未確認。実際にFC2アフィリエイトに登録してログイン後の画面を確認する必要がある

## 次のステップ案

1. FC2アフィリエイトへの登録（個人レベルでは審査はほぼなく即時通過の可能性が高いとされる）を行い、管理画面の実際の機能を確認する
2. 登録後、実際の商品ページでブラウザ開発者ツールを使ってサンプル動画のAJAXエンドポイントを特定するプロトタイプ調査を行う
3. `has_performer` 条件の例外リストに `fc2` を加えるかどうかの設計判断を先に行う
