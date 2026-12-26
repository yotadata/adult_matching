# 女優一覧（/performers）

表示対象は [performer_visibility.md](performer_visibility.md) のとおり。

## 並び順と行分け

- `performers.ruby`（FANZA の読み仮名）の五十音順。濁点・半濁点・小書き文字は区別しない。
- 読みが無くても、名前がかなで始まればその名前を読みとして扱う。
- 読みが分からない人は「他」にまとめて末尾に置く。その中でも記号で始まる名前は最後。
- 「@YOU」のような記号付きの芸名は消さず、読みの位置に並べる。

## 検索

名前と読みの部分一致。ひらがな・カタカナ、全角・半角、大文字・小文字、空白の違いは無視する。`?q=` を使い、行の絞り込みとは併用しない。

## 読みの取り込み

- 新しい女優は日次の FANZA 取り込みで保存する。
- 既存の女優はマイグレーション適用後に一度だけ取り込む: GitHub Actions の「Performer ruby backfill」を手動実行する（または `bash scripts/backfill_performer_ruby/run.sh`）。
