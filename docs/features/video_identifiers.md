# 作品の番号をまとめる表（設計案）

状態: 提案。2026-12-29。この文書では DB もコードも変更しない。

## 目的

作品を指す番号を、1つの表に種類ごとに集める。将来、同じ作品（通常版と特典版、配信サービス違い）をまとめるための土台にする。作品をまとめる処理は、この設計の対象外。

## 決まったことと案

運営者との会話で決まったこと:

- 作品の番号の表を作り、1つの作品に種類ごとの番号を持てるようにする。まず番号を集めることから始める。
- 取得元から取った値を保存する。予想で作った値は扱わない。
- 推定の品番と、人がページを見て確かめた値は、表に入れない。推定の仕組みはなくす。
- API のレスポンスの原本は保存しない。
- 新しいメーカー品番は、メーカー公式サイトではなく FANZA の作品ページから取る。
- 取得について DMM への問い合わせはしない。
- 公式サイトで確認して投入した番号は残す。公式サイトの定期確認はしない。
- FANZA の作品ページの毎日の取得はしない（2026-12-29）。実行場所が日本国内に要り（GitHub の海外のサーバーからは読めなかった）、手元の Mac に頼る形は採らない。

次は案で、まだ合意していない:

- 表の列、制約、公開の権限。
- 番号の種類の分け方（販売店の品番、通販の商品 ID、JAN）と、MGS の値の割り当て。
- 画面が新しい表を読むように切り替えること。
- 古い表、推定の行、スクリプトを消す範囲と順番。
- 取り込みへの追加と、投入の進め方。

FANZA の作品ページを自動で取得してよいかは、確認できていない（次の節）。

## FANZA の作品ページの自動取得（規約の確認）

確認日 2026-12-29。結論: **許されるとは確認できていない。** 読めた規約に自動取得を名指しした条項はないが、許可する記載もない。FANZA 側の規約は読めていない。`robots.txt` は作品ページの取得を断っていない。

| 文書 | 読めたか | 関係する内容 |
|---|---|---|
| [DMM 会員規約](https://terms.dmm.com/member/)（2025-09-19 改定） | 読めた | 第12条の禁止行為: サーバーへの過度の負担（8）、本来の目的と異なる利用（12）、コンテンツの不正な方法での取得（14）。該当するかは当社の裁量で、通知なしに利用制限や退会ができる |
| [DMM ウェブサービス利用規約](https://terms.dmm.com/affiliate_web_service/)（2026-09-01 改定） | 読めた | API で得た情報の利用条件。第9条で、競合するサービスの提供（6）、定めた目的以外の利用（7）を禁じる。ページの取得は扱っていない |
| [DMM アフィリエイト参加規約](https://terms.dmm.com/affiliate_service/)（2026-03-01 改定） | 読めた | 自動取得の条項はない。広告に使える素材は許諾されたものに限る（第4条） |
| FANZA（株式会社デジタルコマース）の利用規約 | **読めていない** | 会員規約の第26条により、FANZA のサービスにはこの規約も適用される |
| `video.dmm.co.jp/robots.txt` | 読めた（運営者が 2026-12-29 に開いて共有） | `User-agent: *` は作品ページ（`/av/content/`、`/amateur/content/`）を断っていない。断るのは買い物かご、マイライブラリ、ブックマーク、`key` 付きの URL、一部の一覧。`Crawl-delay` の指定はない。`Google-Extended` と `Applebot-Extended` は全体を断っている |

`robots.txt` と FANZA の利用規約は、調査に使ったブラウザの安全制限で開けず、回避していない。`robots.txt` で断られていないことは、利用規約上の許可を意味しない。

## FANZA の作品ページを取得するときの決まり（案）

運営者は、名指しの禁止がないことを踏まえ、一般的な慣習に従って取得する方針（2026-12-29）。許可を得たわけではなく、DMM の判断で会員登録を解除されるリスクは残る。

- 取得は 1 件ずつ。間隔は 5 秒を基本とし、3 秒より短くしない。
- 名前を偽らない User-Agent を使う。ログインはしない。
- 始める前に `robots.txt` を確認し、断られている場所は読まない。
- 403、429、CAPTCHA が返ったら、その場で止める。ほかの失敗は 5 件続いたら止める。
- 制限を避ける工夫（IP の切り替え、CAPTCHA の解除、複数の並行実行）はしない。
- 保存するのは、配信品番、メーカー品番、URL、取得日時だけ。画像と紹介文は保存しない。
- DMM から停止を求められたら止める。
- 最初は 20 件で試し、次を確かめてから広げる。
  - 年齢確認の画面が出るか。出る場合に通してよいかは、運営者が決める。
  - メーカー品番が、単純な取得で返る内容に含まれるか。
  - 欄がない作品の扱い。

FANZA と素人の 180,024 件を 5 秒間隔で取ると、止めずに約 10 日半かかる。

### 試行の結果（2026-12-29、運営者の端末で実行。#472）

- Cookie なし: 1 件目が年齢確認へ転送され（302）、中止。
- 「18歳以上」の Cookie あり: 応答は 200。読んだ 5 件すべてで、返る HTML に「メーカー品番」の文字がなく、中止。
- 単純な取得ではメーカー品番を読めない。画面の表示が JavaScript で作られている可能性があるが、HTML を保存していないので確かめていない。
- ブラウザで描画して読むと、5 件（通常 4、素人 1）すべてで配信品番とメーカー品番が読め、運営者が確認した値と一致した。1 件あたり約 1 秒（待ち時間を除く）、通信は 112〜116 件（画像・動画・フォントと DMM 以外を除いた数）。

## 図

番号の流れ（目指す形。取得元から取った値だけを扱う）:

```mermaid
flowchart LR
  api["DMM の API"] -->|"配信品番"| v[("videos")]
  mgs["MGS の作品ページ"] -->|"商品 ID、販売店の品番"| v
  page["FANZA の作品ページ"] -->|"メーカー品番"| t[("video_identifiers")]
  saved["公式サイトで確認済みの分"] -->|"メーカー品番（版ごと）"| t
  v -->|"配信品番、販売店の品番"| t
  t --> screen["画面"]
```

表の関係:

```mermaid
erDiagram
  videos ||--o{ video_identifiers : "番号を持つ"
  video_identifiers {
    bigint id PK
    uuid video_id FK
    text id_type "delivery, maker, retailer, mail_order, jan"
    text value "取得元の表記のまま"
    text search_key "ハイフンを除いた検索用"
    text edition "DVD, Blu-ray など"
    text source "fanza_api, fanza_page, maker_official, mgs"
    text source_url
    timestamptz checked_at
  }
```

## 守ること

1. 取得元に書かれた値を、そのまま保存する。
2. 取れていない番号は、行を作らない。予想で埋めない。
3. 値が食い違っても、出どころごとに両方残す。どれを使うかは後で決める。
4. 変換や突き合わせで作った値は、この表に入れない。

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
                ('fanza_api','fanza_page','maker_official','mgs')),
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

- 公開ロールには読ませない。画面で使うと決めてから権限を足す。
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
| 公式サイトで確認した品番（版ごと） | `maker` / `maker_official` | 確認スクリプトの結果ファイル | 20,184（DVD 17,575、Blu-ray と UHD 2,609） |

合計は約 31.7 万行。表と投入スクリプトは #473。Disk IO を見ながら分けて入れる。

- MGS の品番は、ページの「品番」欄がないと商品 ID で代用して保存している。欄から読んだ値かどうかは区別できない。
- 公式サイトの番号はハイフンがない（`SSIS144`）。official の行の `value` は、表にある値（`SSIS-144`）ではなく、結果ファイルの原文を使う。結果ファイルにない行は表の値を使う。
- 結果ファイルは `scripts/confirm_product_codes/.tmp/will/results.jsonl` にあり、消えるおそれがある。投入の前に `ml/data/` へ退避する。
- 通販の商品 ID と JAN は、今は取得元の値として作品に結び付けられるものがないので、入れない。
- 推定の品番（`video_product_codes` の candidate）と、人がページを見て確かめた値は入れない。

## 推定の仕組みをやめる

配信 ID の変換と DVD 通販の照合で品番を作る仕組みは、廃止する。画面も `video_identifiers` を読むように切り替える。

| やめるもの | 影響 |
|---|---|
| `scripts/verify_product_codes`、`scripts/load_product_codes` | 推定の品番が増えなくなる |
| `video_product_codes` の candidate 73,118 行 | FANZA の品番が出る作品は、89,173 件から公式確認の 16,055 件に減る（画面に出すのはその半分） |
| `video_product_codes` 表 | official の行を `video_identifiers` に移した後に削除する |

- 公式サイトの確認（`scripts/confirm_product_codes`）は、対象を増やさない。確認済みの値は残す。
- 本番の行は、保存してから削除する。
- 新しく取り込む作品の番号を `video_identifiers` に入れる処理は、取り込みに追加する。

## 後で決めること

- 画面でどの番号を出すか。出どころの優先順位。
- 通常版と特典版などを、同じ作品にまとめる条件。
- メーカー・レーベル・シリーズ・監督の ID の保存（DMM の API は `iteminfo` に ID を返すが、今は名前だけ保存している）。
- メーカー品番を全作品分どう取得するか。DMM の API の仕様に、メーカー品番の項目はない。
