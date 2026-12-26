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

### 段階 1: 紐付け

候補（組についての判断）と所属（確定した事実）を分ける。

```
works(id, status, successor_work_id, created_at)                 -- status: active / retired

match_candidates(id, video_low, video_high, rule_version, tier, evidence jsonb, state)
  -- UNIQUE(video_low, video_high), video_low < video_high
  -- state: pending / approved / rejected / withdrawn（現在の状態）
match_decisions(id, candidate_id, decision, actor, rule_version, reason, decided_at)
  -- 追記のみ。decision: approve / reject / revoke

work_changes(id, kind, actor, reason, reverts_change_id, created_at)
  -- kind: create / attach / detach / merge / split / revert
work_memberships(id, video_id, work_id, opened_change_id, closed_change_id)
  -- UNIQUE(video_id) WHERE closed_change_id IS NULL
```

- `videos` は「情報源ごとの掲載」として残す。いいねやリストは `video_id` を指したままで変わらない。
- 最初は画面に出さず、候補の生成と適合率の確認だけを行う。条件と検証は [05](05_matching.md)。

守る条件:

1. 1 つの掲載の有効な所属は最大 1 件（作品と掲載は 1 対多）。
2. 否認された組は、同じ作品に入れない。間接的につながる場合（A=B、B=C、A≠C）も含め、所属を変える前に全組を確認する。
3. 終了した作品に有効な所属はない。
4. 同じ情報源の掲載を 2 件以上入れる場合は、人が確認する。

| 場面 | 扱い |
|---|---|
| 多対一（素人・一般・MGS が同じ作品） | 1 つの作品に複数の所属 |
| 候補の競合（1 件に相手が複数） | 自動にせず保留 |
| 作品どうしの併合 | 古い `work_id` を残し、他方は `retired` にして `successor_work_id` を入れる。URL の転送に使う |
| 統合の取り消し | 判断に `revoke` を追記し、その作品の所属を閉じる。残る承認済みの組で連結をたどり直して開き直す。分かれた側には新しい ID を付ける |
| 取り消しの取り消し | 行は消さず、新しい変更として記録 |
| 再生成 | 否認した組は、条件の版が変わっても自動で承認に戻さない |
| 同時実行 | 対象の作品をロックし、1 回の変更を 1 トランザクションにする |
| `videos` の削除 | 外部キーは `ON DELETE RESTRICT`。先に所属を外す手順を通す |

### 段階 2: 出典と統制

#### 原本の版管理

```
source_records(source, record_type, external_id, current_version, last_checked_at, last_status)
  -- PK(source, record_type, external_id)。record_type: item / actress など
source_record_versions(source, record_type, external_id, version_no, payload jsonb,
  content_hash, hash_rule_version, parser_version, run_id, first_seen_at, last_seen_at)
  -- PK(source, record_type, external_id, version_no)
overrides(entity_type, entity_id, field, value, reason, created_at)
suppressions(entity_type, source, external_key, reason, requested_at)
```

- **版のキー**: `version_no` を使う。内容のハッシュは一意にしない（A → B → A と戻った場合も 3 版にする）。
- **変更検知**: キーを並べ替え、順序に意味のない配列を整列し、頻繁に変わって不要な項目（広告用パラメータ、順位、レビュー件数など）を除いて SHA-256 を取る。**現在の版とだけ**比べる。除外項目の一覧は実データを見て決める（未検証）。
- **ハッシュ規則の変更**: `hash_rule_version` を上げて再計算し、内容が同じなら版を増やさない。
- **取得の失敗と空**: 不完全な応答や解析の失敗では版を作らない。「見つからない」は `last_status` に記録し、空の版にしない。

保持期間（案。容量は**未計測**）:

| 対象 | 期間 |
|---|---|
| 現在の版、最初の版 | 掲載がある限り |
| その他の版 | 13 か月 |
| 手修正や復元で参照した版 | 掲載がある限り |
| 削除を求められた内容 | 版も含めて消し、消した事実だけ残す |

決定の前に、1 日分（約 180 件）の実データで 1 件の大きさと変化の頻度を測る。取得元の規約で保存できる範囲の確認も前提。

**復元の手順**:

1. 対象の版を選ぶ。
2. 現在値との差分を出し、書き込まずに確認する。
3. `parser_version` に対応する変換で反映する。`overrides` と `suppressions` を優先する。
4. タグと出演者は追加だけでは戻らないため、差分で追加と削除を行う。
5. 変更として記録し、並び順テーブル、件数、埋め込みの整合を確認する。

限界: 導入前の状態は復元できない。解析の変換を残していない版は、原本の参照だけになる。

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
