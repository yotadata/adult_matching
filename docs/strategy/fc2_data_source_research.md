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
- 公開期間: FANZA/MGSは企業カタログのため商品が削除されにくいが、FC2は個人出品者が自由に商品を取り下げたり、規約違反で削除されたりする可能性が高い。`videos`テーブルには `distribution_started_at`（公開開始）はあるが、**取り下げ・販売終了を表すカラムがない**。一度取り込んだ商品が後から購入不可になるケースがFC2では他ソースより多いと想定されるため、定期的に商品ページの生存確認（404・削除検知）を行うバッチと、削除を表すステータス管理（例: `is_active`カラムやフィード除外条件への反映）が必要になりそう

## 追加検証: アフィリエイト管理画面とembedの実態（ログイン後の画面共有による検証）

ユーザーがFC2アフィリエイト管理画面の「対象商品一覧」画面を共有し、以下が判明した。

- 管理画面は商品ごとに **商品ID／タイトル／販売価格(pt)／紹介料(pt)／トラッキング付きURL** を構造化された表形式で提供している（`https://adult.contents.fc2.com/article/<id>/?tag=<token>`）
- 同じ画面で提示された埋め込みコード例:
  ```html
  <iframe width="640" height="360" src="https://adult.contents.fc2.com/embed/<id>?i=<token>" frameborder="0" allowfullscreen></iframe>
  ```
  商品ページURLの`tag=`と埋め込みiframeの`i=`は同じ値（例: `TkRFd05USTRNVFk9`）。
- この値をbase64で2段デコードすると `41052816` という数値になった（`TkRFd05USTRNVFk9` → `NDEwNTI4MTY=` → `41052816`）。`https://adult.contents.fc2.com/aff.php?aid=index&affuid=TkRFd05USTRNVFk9` というURLも存在し、`affuid`という命名から、**この値は商品ごとのトークンではなく、アフィリエイター（キュレーター）個人のID をエンコードしたものである可能性が高い**。
- つまり `tag=` / `i=` パラメータは商品が変わっても同一アフィリエイターであれば固定値であり、**「商品ID + 自分のaffuidエンコード値」を組み合わせれば、ログインせずに任意商品の埋め込みURLを構築できる可能性がある**（要検証）。

### この発見が設計に与える影響

- サンプル動画取得は「MGSのような非公開AJAXエンドポイントの逆算」ではなく、**「FC2公式のiframe埋め込みをそのまま使う」方式に変更できる可能性が高い**。`videos.sample_video_url` にmp4直URLを入れる前提だったが、FC2は **iframe埋め込み用URL** を保存し、フロントエンドの再生コンポーネント側でmp4直再生ではなくiframe埋め込み表示に対応する改修が必要になる（既存のFANZA/MGSの再生UIとは扱いが異なる）
- `affuid`がキュレーター個人のアフィリエイトIDだとすると、`curator_mvp.md`の`affiliate_fc2_id`カラムに保存する値はこの英数字トークン（あるいは元の数値ID）になる。商品ごとのURL生成時に `https://adult.contents.fc2.com/article/<external_id>/?tag=<curatorのaffiliate_fc2_id>` のように組み立てれば良い可能性が高い
- 一方で「対象商品一覧」というUI名称から、これが**全商品ではなく何らかの選定基準のある商品リスト**である可能性は残る。全商品をカバーできるか、商品一覧ページ（カタログ）が別途あるかは未確認

### 確定: `tag=`/`i=`はアフィリエイター固定値

別商品（商品ID `4891951`）でも `tag=` / `i=` の値が `TkRFd05USTRNVFk9` で同一であることを確認した。これにより**「商品IDを変えれば、ログイン・商品ごとの個別取得をせずに、任意の商品の購入URL・埋め込みURLを組み立てられる」**ことが確定した。

```
https://adult.contents.fc2.com/article/<商品ID>/?tag=<curatorのaffiliate_fc2_id>
https://adult.contents.fc2.com/embed/<商品ID>?i=<curatorのaffiliate_fc2_id>
```

これにより、商品データ収集（タイトル・タグ・価格等のメタデータ）は商品ページのスクレイピングで行い、リンク生成自体は `affiliate_fc2_id` + 商品IDの文字列結合だけで済む。MGSのような「サンプル動画URLを商品ごとに動的取得する」手間が不要になり、実装が大幅に簡略化される可能性が高い。

## 未解決の課題

- 管理画面の「対象商品一覧」が全商品をカバーするものか、限定的なキャンペーン対象なのかが未確認
- iframe埋め込み（`/embed/<id>?i=<token>`）が実際に動画を再生するか（未認証アクセスで再生可能か）は静的HTML取得では確認できず、ブラウザでの動作確認が必要
- フロントエンドの動画再生コンポーネントがiframe埋め込み方式に対応できるかの実装影響範囲の調査が必要（[VideoListSection](frontend/src/app/list/[token]/page.tsx)等、既存はmp4直再生を前提にしている可能性）

- 公開期間の管理: 取り込んだFC2商品が販売終了・削除済みになっていないかを継続的に検知する仕組みが、FANZA/MGSの既存スクレイパーにはない（前提として企業カタログは安定的なため）。FC2向けに新規で「定期的な生存確認バッチ」を設計する必要がある

## 次のステップ案

1. `/embed/<id>?i=<token>` のiframeが実際にブラウザで再生されるか確認する（未認証アクセスで再生可能か）
2. 「対象商品一覧」が全商品をカバーするカタログなのか、限定リストなのかを確認する。限定リストの場合、収集可能な商品の母数が想定より小さくなる
3. `has_performer`条件の例外リストに`fc2`を加える設計判断とあわせて、フロントエンドのiframe再生対応（既存のmp4直再生UIとの違い）の実装範囲を見積もる
4. キュレーターごとに異なる`affiliate_fc2_id`を使うURL生成ロジックを `frontend/src/app/list/[token]/page.tsx` の `toAffiliateUrl` 同様の関数として設計する
5. 公開期間管理の設計: 商品削除・販売終了を検知する定期バッチ（例: 既存の`scripts/ingest_*`系と同様の構成で再訪問チェックを行うジョブ）と、削除済み商品をフィード・キュレーターリストから除外する仕組み（`is_active`相当のカラム追加や既存`videos_feed_eligible_idx`への反映）を検討する
