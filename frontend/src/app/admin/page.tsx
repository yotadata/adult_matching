import Link from 'next/link';
import { ImageIcon } from 'lucide-react';

export default function AdminPage() {
  return (
    <div>
      <h1 className="text-xl font-bold mb-6 text-white">管理ダッシュボード</h1>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        <Link
          href="/admin/post-assistant"
          className="block p-6 rounded-xl bg-gray-800 border border-gray-700 hover:border-purple-500 hover:bg-gray-750 transition-colors group"
        >
          <div className="flex items-center gap-3 mb-2">
            <ImageIcon className="text-purple-400 group-hover:text-purple-300" size={22} />
            <span className="font-semibold text-white">投稿補助</span>
          </div>
          <p className="text-sm text-gray-400">
            サンプル画像から素材を選んで黒帯加工し、X投稿用の画像を作成します。
          </p>
        </Link>
      </div>
    </div>
  );
}
