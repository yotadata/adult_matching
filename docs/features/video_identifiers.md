# 作品の番号をまとめる表（設計案）

状態: 提案。2026-12-29。この文書では DB もコードも変更しない。

## 目的

作品を指す番号を、1つの表に種類ごとに集める。将来、同じ作品（通常版と特典版、配信サービス違い）をまとめるための土台にする。作品をまとめる処理は、この設計の対象外。

## 守ること

1. 取得元に書かれた値を、そのまま保存する。
2. 取れていない番号は、行を作らない。予想で埋めない。
3. 値が食い違っても、出どころごとに両方残す。どれを使うかは後で決める。
4. 変換で作った既存の値は、`estimate` と分かる形で残す。

## 番号の種類

| `id_type` | 呼び方 | 意味 | 例 |
|---|---|---|---|
| `delivery` | 配信品番 | 配信サイトが作品を指す番号（DMM の API では `content_id`） | `jmty00087` |
| `maker` | メーカー品番 | メーカーが付けた番号。版で分かれる場合は版の名前を持つ | `JMTY-087`、`9SNOS233` |
| `retailer` | 販売店の品番 | 販売店が表示する番号。メーカー品番と同じとは限らない | `300MIUM-941` |
| `mail_order` | 通販の商品 ID | DVD 通販の商品を指す番号。品番とは呼ばない | `9snos131` |
| `jan` | JAN コード | 通販の商品のバーコード。版ごとに違う | `4550566470671` |

## 表（案）

```sql
create table public.video_identifiers (
  id          bigint generated always as identity primary key,
  video_id    uuid not null references public.videos (id) on delete cascade,
  id_type     text not null check (id_type in ('delivery','maker','retailer','mail_order','jan')),
  value       text not null check (value <> ''),
  -- 検索と照合にだけ使う。表示や作品の統合の根拠にはしない
  search_key  text generated always as (upper(replace(value, '-', ''))) stored,
  edition     text,  -- DVD、Blu-ray など、取得元の表記のまま。不明は null
  source      text not null check (source in
                ('fanza_api','fanza_page','maker_official','mgs','estimate')),
  source_url  text,
  checked_at  timestamptz,  -- 取得元を見た日時。不明は null
  created_at  timestamptz not null default now(),
  unique nulls not distinct (video_id, id_type, source, edition, value)
);
create index on public.video_identifiers (search_key);

alter table public.video_identifiers enable row level security;
revoke all on public.video_identifiers from anon, authenticated;
grant select, insert, update, delete on public.video_identifiers to service_role;
```

- 公開ロールには読ませない。推定値が混じるため、画面で使うと決めてから権限を足す。
- 種類と出どころを増やすときは、`check` の変更が必要。
- `value` に形の制約を付けない。いまの `video_product_codes.code` は `^[A-Z]+-[0-9]{3,}$` に限っていて、正しい値の `29ID-016` や `T38-020` が入らない。
- 同じ値が別の作品に付くことは、制約で禁じない。重複は確認の対象として数える。

## 最初に入れるもの

件数は 2026-12-29 までの集計。

| 入れるもの | `id_type` / `source` | 元 | 件数 |
|---|---|---|---:|
| FANZA・素人の配信品番 | `delivery` / `fanza_api` | `videos.external_id` | 180,024 |
| MGS の商品 ID | `delivery` / `mgs` | `videos.external_id` から `mgs_` を除く | 58,258 |
| MGS の品番 | `retailer` / `mgs` | `videos.maker_code` | 58,258 |
| 公式サイトで確認した品番 | `maker` / `maker_official` | `video_product_codes`（official） | 16,055 |
| 公式サイトの版ごとの番号 | `maker` / `maker_official` | 確認スクリプトの結果ファイル | Blu-ray と UHD で約 2,600 |
| 推定の品番 | `maker` / `estimate` | `video_product_codes`（candidate） | 73,118 |
| 照合に使った通販の ID | `mail_order` / `estimate` | `video_product_codes.dvd_content_id` | 89,173 |
| ページで人が確認した品番 | `maker` / `fanza_page` | 下の表 | 5 |

合計は約 48 万行。Disk IO を見ながら分けて入れる。

- MGS の品番は、ページの「品番」欄がないと商品 ID で代用して保存している。欄から読んだ値かどうかは区別できない。
- 公式サイトの番号はハイフンがない（`SSIS144`）。official の行の `value` は、表にある値（`SSIS-144`）ではなく、結果ファイルの原文を使う。結果ファイルにない行は表の値を使う。
- 結果ファイルは `scripts/confirm_product_codes/.tmp/will/results.jsonl` にあり、消えるおそれがある。投入の前に `ml/data/` へ退避する。
- JAN は、今は入れる元がない。

ページで確認した値（運営者が 2026-12-29 に確認）:

| 配信品番 | メーカー品番 |
|---|---|
| `snos00131` | `SNOS-131` |
| `5529id00016` | `29ID-016` |
| `55t038020` | `T38-020` |
| `ac001` | `AC-001` |
| `jmty00087` | `JMTY-087` |

## この段階で変えないこと

- 画面は今のまま `video_product_codes` と `videos.maker_code` を読む。
- そのため、誤りと分かっている推定値（少なくとも 285 件）は、画面に出る状態が続く。直し方は別に決める。
- 新しく取り込む作品の番号は、この段階では自動で入らない。取り込みへの追加は表を作った後。

## 後で決めること

- 画面でどの番号を出すか。出どころの優先順位。
- 通常版と特典版などを、同じ作品にまとめる条件。
- メーカー・レーベル・シリーズ・監督の ID の保存（DMM の API は `iteminfo` に ID を返すが、今は名前だけ保存している）。
- メーカー品番を全作品分どう取得するか。DMM の API の仕様に、メーカー品番の項目はない。
