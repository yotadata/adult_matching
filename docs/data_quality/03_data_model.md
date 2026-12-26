# データモデルの課題と設計案

## 現在の構造

`videos`（情報源ごとに 1 行。メーカー・レーベル・シリーズは文字列）、`performers`、`tags` と `tag_groups`、中間テーブル `video_performers`・`video_tags`。

## 課題一覧

| # | 対象 | 課題 | 影響 | 優先度 |
|---|---|---|---|---|
| M1 | 作品 | 「作品」と「配信情報」が同じ行。情報源をまたぐ同一作品を表せない | 重複表示、比較できない | 高 |
| M2 | 出典 | 原本・取得日時・履歴がない | 原因調査と復元ができない | 高 |
| M3 | 訂正・削除 | 非表示の指定、手修正の保持、再取り込みの抑止がない | 訂正や非表示が保たれない | 高 |
| M4 | 別名 | 別名テーブルがない。括弧書きの名前が 336 件。改名で旧名が消える | 検索漏れ、紐付け失敗 | 中 |
| M5 | 同一人物 | 識別は FANZA 女優 ID と名前だけ。`name` で upsert する経路があるが、`name` に一意制約はない | ID のない名前は失敗するか、同名を取り違える恐れ | 中 |
| M6 | メーカーほか | マスタがなく文字列。表記差がそのまま別物になる | 一覧の分裂 | 中 |
| M7 | タグ | 情報源の区別がない。同名のタグは同じ意味として扱う。未分類 499、未使用 446 / 813 | 意味の混同 | 中 |
| M8 | 配信サービス・販売 | サービスは `source` の文字列だけ。 価格は 1 値で、時点も販売形態もない。配信終了は未リリース | 価格の履歴や比較ができない | 低〜中 |
| M9 | 矛盾 | 情報源間の採用ルールがない | 統合時に値が決まらない | 中（M1 と同時） |

M5 は取り込みコードを読んだ判断で、実際に失敗するかは試していない。

## 設計案（段階的に、既存の行は変えない）

### 段階 1: 紐付けだけを追加する

```
works(id, created_at)
work_links(video_id PK, work_id, method, score, status, decided_by, decided_at)
  -- status: auto / confirmed / rejected
work_link_history(video_id, old_work_id, new_work_id, status, changed_at, reason)
```

- `videos` は「情報源ごとの掲載」として残す。いいねやリストの参照先は変わらない。
- 取り消しは `work_links` の状態変更だけで済む。
- 最初は画面に出さず、候補の生成と適合率の確認だけを行う。

候補の段階分け:

| 段階 | 条件 | 扱い |
|---|---|---|
| A | 品番キー一致かつ題名一致 | 自動（抜き取り確認の後） |
| B | 品番キー一致、再生時間 ±2 分、メーカー一致か発売日 ±14 日 | 確認して合格率が高ければ自動 |
| C | 品番キー一致のみ | 自動にしない |

品番キーは、FANZA の接頭辞（`h_1234` や数字）と MGS の先頭の数字を外し、英字部と数値（ゼロ埋めを除く）にしたもの。末尾の `ai`（AI リマスター版）は区別する。品番キーが取れない作品（FANZA 約 1.3 万、MGS 約 1.8 千）は対象外になる。

### 段階 2: 出典と統制

```
source_records(source, external_id, payload jsonb, content_hash, first_fetched_at, last_fetched_at)
  -- content_hash が変わったときだけ版を増やす
overrides(entity_type, entity_id, field, value, reason, created_at)
suppressions(entity_type, source, external_key, reason, requested_at)
```

- 取り込みは `suppressions` を見てから書き込み、`overrides` の項目は上書きしない。
- 原本は容量が大きい。保存する項目、保持期間、保存先（DB かストレージか）を、実データの大きさを測ってから決める。取得元の規約で保存できる範囲の確認が前提。

採用ルールの初期案:

| 属性 | ルール |
|---|---|
| 出演者 | 女優 ID で紐付いた FANZA を優先し、ないときに MGS で補う。食い違いは記録 |
| 監督・シリーズ | 値がある方。両方あって違えば FANZA |
| タグ | 和集合。出どころを保持 |
| メーカー・レーベル | 対応表で正規化した値 |
| 発売日・価格 | 統合しない。配信サービスごとに表示 |

### 段階 3: エンティティの整理

- `performer_aliases(performer_id, alias, source, valid_from)`。改名時に旧名を残す。同名は自動で統合しない。
- `makers`・`labels`・`series` と、情報源の表記との対応表。
- `source_tags(source, raw_name)` → `tags` の対応表。
- `offers(video_id, price, observed_at, available)`。
