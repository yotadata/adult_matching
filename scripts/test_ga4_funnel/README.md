# GA4 ファネル計測のブラウザテスト

```bash
bash scripts/test_ga4_funnel/run.sh
```

アプリを本番ビルドし、偽の Supabase と本物の gtag.js を使って、GA4 へ送られる内容を確認する。
実行中はネットワークを切るので、GA4 にも本番 DB にも何も届かない。`DEBUG_HITS=1` で失敗時の送信内容を表示する。

確認していないこと: GA4 の受信側（DebugView・レポート）、実際の Supabase の応答、公開リストの詳細モーダルの `view_item`。
