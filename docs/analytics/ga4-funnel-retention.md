# GA4 でのファネル・定着率の分析手順（プロパティ 505974049）

イベント定義は [event-spec.md](event-spec.md)。以下の画面手順は実データでは未確認（本番反映前のため）。
日付の区切りはプロパティのタイムゾーン（America/Los_Angeles）で、日本時間とは一致しない。
事業KPIとしての暦月ログインMAUと、下記の直近30日MAU（WAU / MAU用）の定義の違いは [事業KPIツリー](../strategy/business_kpi_tree.md) を参照する。

## 1. デプロイ前に必要なこと

1. **利用者への告知と同意**: Google の User-ID ポリシーは告知を必須とし、同意かオプトアウト手段を求めている。ログイン前後の利用を結び付けるには同意が必要。`/privacy` と登録・ログイン画面の一文で対応する（連絡先と制定日は公開前に記入）。ログインしたままの既存利用者には一文が表示されない。
2. **カスタムディメンション**（管理 → カスタム定義）: イベントスコープ `login_status`, `view_surface`, `favorite_source`、ユーザースコープ `is_operator`。登録前の分は集計できない。
3. **レポート用識別子**（管理 → レポート用識別子）: 「ハイブリッド」か「計測データ」になっていることを確認する（どちらも User-ID を使う）。
4. **キーイベント**: `affiliate_click`, `sign_up` の登録を推奨。

## 2. 収益化ファネル（全ユーザー）

探索 → 目標到達プロセスデータ探索。

| 段階 | 条件 |
|---|---|
| 1 サイト訪問 | `page_view` |
| 2 作品詳細閲覧 | `view_item` |
| 3 アフィリエイトクリック | `affiliate_click` |

- 「オープン目標到達プロセス」はオフ、各段階は「間接的な後続」。
- 内訳: 「セッションの参照元 / メディア」「ランディング ページ」「新規 / 既存」を切り替える。内訳は最初の段階の値で分かれる。
- ログイン別: 段階 1 の条件に `login_status` を足したファネルを 2 つ作る。
- FANZA / MGS 別: 段階 3 の条件を `affiliate_provider` で絞ったファネルを 2 つ作る。
- クリック位置・ページ種別は自由形式で、行に `placement_id` と `page_type`、値にイベント数、フィルタ `affiliate_click`。
- swipe のカードと、各一覧のカードから直接ストアへ行くクリックは段階 2 を通らないので、このファネルには入らない。全クリック数は自由形式の表で見る。
- 成果（段階 4）は ASP のレポートを別に見る。GA4 の利用者とは照合できないので、ファネルの段階にしない。

### クリック率

自由形式で、列に `イベント名`（`affiliate_impression`, `affiliate_click`）、行に「新規 / 既存」または `login_status`。CTR = クリック数 ÷ 表示数。

## 3. 定着率（ログインユーザー）

### GA4 の画面で見られる近似値

探索 → コホートデータ探索。登録条件は `sign_up`、継続条件は `page_view`、粒度は日別（週別も可）、計算は「標準」。
セグメントで `is_operator = true` のユーザーを除外する。

定義との違い:
- 「日」は米国太平洋時間。
- 継続条件の `page_view` を「ログイン状態のもの」に限定できない。
- 観測期間が終わっていないコホートを分母から除く指定ができない。該当するセルは自分で除いて読む。
- WAU / MAU は「アクティブ ユーザー」の 7 日・30 日指標で、`page_view` ではなくエンゲージメントを基準にする。

### 定義どおりの値には BigQuery が必要

GA4 → BigQuery のエクスポートは**設定した日以降しか出力されない**。無料枠には上限と、テーブルの有効期限がある。設定は未実施。
以下の SQL はエクスポートがないため未実行。`PROJECT.DATASET` は置き換える。

```sql
WITH ev AS (
  SELECT user_id, event_name,
    DATE(TIMESTAMP_MICROS(event_timestamp), 'Asia/Tokyo') AS d,
    (SELECT value.string_value FROM UNNEST(event_params) WHERE key = 'login_status') AS login_status,
    (SELECT value.string_value FROM UNNEST(user_properties) WHERE key = 'is_operator') AS is_operator
  FROM `PROJECT.DATASET.events_*`
  WHERE user_id IS NOT NULL
),
excluded AS (  -- 確認済みの運営アカウントの UUID は配列に足す
  SELECT user_id FROM ev WHERE is_operator = 'true'
  UNION DISTINCT SELECT * FROM UNNEST(CAST([] AS ARRAY<STRING>))
),
reg AS (
  SELECT user_id, MIN(d) AS d0 FROM ev
  WHERE event_name = 'sign_up' AND user_id NOT IN (SELECT user_id FROM excluded)
  GROUP BY user_id
),
active AS (
  SELECT DISTINCT user_id, d FROM ev WHERE event_name = 'page_view' AND login_status = 'logged_in'
),
feature AS (  -- 後から使った人が有利にならないよう、登録日の利用で分ける
  SELECT user_id,
    LOGICAL_OR(event_name = 'list_create') AS made_list,
    LOGICAL_OR(event_name = 'list_item_add') AS added_item,
    LOGICAL_OR(event_name = 'favorite_add') AS favorited
  FROM ev JOIN reg USING (user_id) WHERE ev.d = reg.d0
  GROUP BY user_id
),
last_day AS (SELECT DATE_SUB(MAX(d), INTERVAL 1 DAY) AS d FROM ev)
SELECT n AS day_n, made_list,  -- added_item, favorited に替えて比較する
  COUNT(*) AS users, COUNTIF(a.user_id IS NOT NULL) AS retained,
  SAFE_DIVIDE(COUNTIF(a.user_id IS NOT NULL), COUNT(*)) AS retention
FROM reg
LEFT JOIN feature USING (user_id)
CROSS JOIN UNNEST([1, 7, 30]) AS n
CROSS JOIN last_day
LEFT JOIN active a ON a.user_id = reg.user_id AND a.d = DATE_ADD(reg.d0, INTERVAL n DAY)
WHERE DATE_ADD(reg.d0, INTERVAL n DAY) <= last_day.d
GROUP BY day_n, made_list
ORDER BY day_n, made_list;
```

WAU / MAU は同じ `active` から、基準日までの 7 日と 30 日の `COUNT(DISTINCT user_id)` を割る。
機能を使った人の継続率が高くても、機能が原因とは言えない。

## 4. 運営者と Bot の除外

| 方法 | 長所 | 短所 |
|---|---|---|
| GA4 のデータフィルタで除外 | 全レポートに効く | 除外したデータは戻せない。ユーザープロパティでは指定できない |
| 分析時に除外（セグメント・SQL） | やり直せる | 探索ごとに指定が必要。標準レポートには残る |

分析時の除外を使う。`is_operator` は `is_admin` のアカウントに反映日以降だけ付く。表示名「性癖ラボ」「まし」「ねこ」が `is_admin` かは未確認。違う場合は、権限を増やさず、確認した UUID を分析側の除外リストに入れる。

Bot は GA4 の既知の Bot 除外（自動）と `robots.ts` に任せ、追加の判定は入れていない。Vercel の画面側の設定は未確認。
