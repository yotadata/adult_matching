import type { Metadata } from 'next';

// 画面側で作品を読み込む検索画面で、サーバーの HTML に作品が無いため索引させない
export const metadata: Metadata = {
  title: { absolute: '作品をさがす | 性癖ラボ' },
  robots: { index: false, follow: true },
};

export default function ExploreLayout({ children }: { children: React.ReactNode }) {
  return children;
}
