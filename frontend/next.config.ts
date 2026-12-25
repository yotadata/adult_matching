import type { NextConfig } from "next";
import { withSentryConfig } from "@sentry/nextjs";

const nextConfig: NextConfig = {
  images: {
    domains: ['pics.dmm.co.jp', 'awsimgsrc.dmm.co.jp'],
    // MGS のジャケット画像。ホスト全体ではなく /images/ 配下の https だけを許可する。
    remotePatterns: [{ protocol: 'https', hostname: 'image.mgstage.com', pathname: '/images/**' }],
    // Reduce repeat image transformations for stable external thumbnails.
    // Four hours matches the newer Next.js default without a long stale-image window.
    minimumCacheTTL: 14400,
  },
  async redirects() {
    return [
      {
        source: '/:path*',
        has: [{ type: 'host', value: 'seihekilab.com' }],
        destination: 'https://www.seihekilab.com/:path*',
        permanent: true,
      },
    ];
  },
};

export default withSentryConfig(nextConfig, {
  org: process.env.SENTRY_ORG,
  project: process.env.SENTRY_PROJECT,
  // DSN 未設定時はソースマップアップロードをスキップ
  silent: !process.env.SENTRY_AUTH_TOKEN,
  authToken: process.env.SENTRY_AUTH_TOKEN,
  // ビルド時のソースマップをサーバーに送信後、本番バンドルから除去
  widenClientFileUpload: true,
  sourcemaps: {
    deleteSourcemapsAfterUpload: true,
  },
  disableLogger: true,
  automaticVercelMonitors: false,
});
