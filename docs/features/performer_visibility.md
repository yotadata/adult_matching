# 出演者の表示条件

## 背景

MGS の取り込みは、出演欄の文字列を検査せずに `performers` へ登録する。素人系では「大学生」「20歳」「名前 25歳 職業」などが女優として登録される（2026-12-25 時点で約 7,300 件）。

## 表示条件

- `performers.fanza_actress_id` がある行だけを表示する（RLS と DB 関数の結合条件）。
- 女優一覧・検索候補・サイトマップは、さらに出演作が 1 件以上ある人だけ（`listed_performers`、毎日 UTC 23:30 に更新）。
- データは削除していない。MGS にしか出ない実在の女優の一部も非表示になる。

新しい DB 関数で `SECURITY DEFINER` を使う場合は RLS が効かないため、`fanza_actress_id is not null` を条件に入れる。

## MGS の取り込み

FANZA の女優 ID がある女優と名前（または括弧内の別名）が一致する場合だけ紐づけ、新しい出演者は登録しない。年齢が書かれた出演欄、3 文字以下のかなだけの名前、同名が複数ある名前は紐づけない（`scripts/ingest_mgs/performerMatch.ts`）。

## 戻し方

`performers` のポリシー `read listed performers` を `using (true)` に戻し、各関数から追加した条件を外すマイグレーションを作る。

## 未対応

- 非表示にした行の削除・統合。
- `scripts/gen_tweet` と埋め込み生成は、非表示の行も参照する。
