import type { Metadata } from "next";
import "./globals.css";
import ClientLayout from './ClientLayout';
import { Toaster } from 'react-hot-toast';
import Script from 'next/script'; // ★ 追加

export const metadata: Metadata = {
  title: { default: "性癖ラボ | お気に入りのAV作品・女優をリストで紹介", template: "%s | 性癖ラボ" },
  description: "好きな作品や女優をリストにまとめて公開・シェア。スワイプで好みに合う作品も見つかります。",
  metadataBase: new URL('https://www.seihekilab.com'),
  icons: {
    icon: [
      { url: '/seiheki_icon.png' },
      { url: '/icon.png' },
    ],
    shortcut: ['/seiheki_icon.png'],
    apple: ['/apple-icon.png'],
  },
  openGraph: {
    title: "性癖ラボ | お気に入りのAV作品・女優をリストで紹介",
    description: "好きな作品や女優をリストにまとめて公開・シェア。スワイプで好みに合う作品も見つかります。",
    url: 'https://www.seihekilab.com',
    siteName: '性癖ラボ',
    locale: 'ja_JP',
    type: 'website',
    images: ['/opengraph-image.png'],
  },
  twitter: {
    card: 'summary_large_image',
    title: "性癖ラボ | お気に入りのAV作品・女優をリストで紹介",
    description: "好きな作品や女優をリストにまとめて公開・シェア。スワイプで好みに合う作品も見つかります。",
    images: ['/twitter-image.png'],
  },
  verification: {
    google: 'IDNQh6qoo-tpim03wuI8PUzB4iLQuioKba7w29EfLXU',
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="ja">
      <body className="antialiased">
        <ClientLayout>
          {children}
        </ClientLayout>
        <Toaster />
        {/* GA4 の設定（gtag config）は認証状態が分かってから lib/analytics.ts で行う */}
        {process.env.NEXT_PUBLIC_GA_MEASUREMENT_ID ? (
          <Script
            strategy="afterInteractive"
            src={`https://www.googletagmanager.com/gtag/js?id=${process.env.NEXT_PUBLIC_GA_MEASUREMENT_ID}`}
          />
        ) : null}
      </body>
    </html>
  );
}
