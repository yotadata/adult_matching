# 計測の現状監査（2026-12-25 時点）

調査はすべて読み取り専用。GA4 の数値は 2026-11-25〜12-24。

## 要約

- FANZA クリックは一部計測済み（`fanza_link_click` 353 件 / 317 ユーザー）。ただし導線は一部だけで、MGS と表示回数は計測できていない。
- アクセスの 96.75% が Organic Search（google 75%、yahoo 19%）。急増は 12/20 から。
- `/swipe` の VR 導線はアフィリエイト ID なしで FANZA に遷移している（下記）。
- GA4 のタイムゾーンが米国ロサンゼルス、通貨が USD。
- 調査時にログインしていた DMM アフィリエイトのアカウントは `yotadata2-*` を持たない別アカウント。成果データは未取得。

## 既存計測の一覧

| 対象 | 実装 | 内容 |
|---|---|---|
| GA4 (gtag.js) | `frontend/src/app/layout.tsx` | GTM は不使用。ページビューは gtag の自動計測 |
| ヘルパー | `frontend/src/lib/analytics.ts` | `gtag` が無ければ何もしない |
| `fanza_link_click` | 作品詳細、詳細モーダル | `video_id`, `source` |
| `liked_list_product_click` | いいね一覧 | `video_id`, `external_id` |
| `click`（拡張計測） | GA4 標準 | 348 件。外部リンククリック |
| レコメンド・診断・認証系 | 各画面 | `recommend_*`, `quiz_*`, `swipe_action` など |

GA4 で確認できたイベントは 33 種類。

## アフィリエイト導線

| placement_id | 場所 | 変更前のクリック計測 |
|---|---|---|
| `video_detail_main` | `/videos/[id]` | あり |
| `video_modal_main` | 作品詳細モーダル | あり |
| `liked_drawer_card` | いいね一覧 | あり（別イベント名） |
| `video_list_card` | 作品カード一覧 | なし |
| `explore_liked_card` | `/explore` のいいね済みカード | なし |
| `grid_liked_modal` | `/grid` のいいね済みモーダル | なし |
| `public_list_card` | 公開リスト | なし |
| `public_list_sample_modal` | 公開リストのサンプル再生 | なし |
| `swipe_vr_overlay` | `/swipe` の VR 作品 | なし |

出演者ページ・タグページには外部への導線がなく、作品詳細への内部リンクのみ。ランキングページは無い。

## 収益に影響する問題

1. **`/swipe` の VR 導線に ID が付かない。** `videos-feed` が `product_url` を返さないため、`resolveFanzaVrUrl` が `https://video.dmm.co.jp/av/content/?id=...` を直接開く。成果にならない。
2. 同じ理由で `/swipe` の X 共有ボタンに渡る URL が空になる（コード上の確認。画面では未確認）。
3. `/explore` と `/grid` の「本編を見る」は、いいねした作品にしか出ない。
4. サンプル動画の iframe 内クリックは計測できない。

DB の `affiliate_url` は、抽出した 1,000 件では FANZA 552 件すべてが `af_id=yotadata2-990`、MGS 448 件すべてが `aff=` 付きだった。MGS 全件に欠損は無い。FANZA 全件の欠損確認はタイムアウトで未完了。
コードの既定 ID は `yotadata2-001` で DB と異なる。`-990` 番台は API 用 ID のため、成果がどの ID に計上されるかは正しいアカウントのレポートで確認する。

## GA4 の設定

| 項目 | 現状 | 影響・推奨 |
|---|---|---|
| タイムゾーン | America/Los_Angeles | 日次が JST と 17 時間ずれる。Asia/Tokyo へ変更推奨（過去分は変わらない） |
| 通貨 | USD | JPY 推奨 |
| データストリーム URL | `adult-matching.vercel.app` | 受信はできている。表示上の不一致 |
| カスタムディメンション | 0 件 | 導線別分析には登録が必須 |
| キーイベント | 0 件 | `affiliate_click` を登録推奨 |
| イベントデータ保持 | 2 か月 | 探索レポート用に 14 か月へ変更推奨 |

拡張計測の個別設定、Search Console とのリンク、ランディングページ・デバイス・国の内訳は未確認。

## Search Console（`sc-domain:seihekilab.com`）

直近 3 か月: クリック 2,040、表示 64,300、CTR 3.2%、平均掲載順位 9.6。
GA4 の Organic Search 3,932 セッションとは定義も期間も異なるため、同じ指標として比較しない。

## Bot の疑い

判定不能。エンゲージメント率 36%、平均エンゲージメント時間 5〜6 秒と短いが、流入は日本の google / yahoo が中心で Search Console のクリックも同時期に増えている。これだけで Bot とは言えない。

## 機微情報

- `page_view` の URL（作品 ID）とページタイトル（作品名）は GA4 に送られている。
- `fanza_link_click` は `video_id` を送っている。
- 今回追加するイベントは、作品 ID・タイトル・検索語を送らない。

## 成果データ（FANZA / MGS）

- DMM アフィリエイトのレポート画面は、報酬別・サービス別・商品別がある。`yotadata2-*` のアカウントでのログインが必要。
- DMM の公開 API は商品情報用で、成果レポート API は確認できていない。
- MGS の成果レポートは未確認。
- ASP の成果を個々のセッションに紐付ける手段は確認できていないため、成果はサイト全体の値として扱う。

## 既存の監視シート

「GA4日次監視」に `Daily` / `Channel` / `Status` があり、毎日 07:45 JST 頃に更新されている。別プロジェクトと共用。生成元は未確認。

## 利用できるもの・追加で必要なもの

| 項目 | 状態 |
|---|---|
| GA4 / Search Console / Sheets | ブラウザでログイン済み |
| GitHub CLI | 利用可 |
| Supabase | REST で読み取り可 |
| Looker Studio | 未確認 |
| FANZA 成果 | `yotadata2-*` アカウントのログインが必要 |
| MGS 成果 | ログインが必要 |

## 優先順位

1. 全導線の表示・クリック計測（PR 1）
2. `/swipe` VR 導線への ID 付与
3. GA4 設定変更とカスタムディメンション登録
4. 成果データの取り込み（PR 2）
5. 監視（PR 3）と Looker Studio
