import LinkChips from '@/components/LinkChips';
import { getPerformerGenres, performerTagPath } from '@/lib/performerTags';

// 女優ページの「ジャンル別の作品」。検索に出さない組み合わせへのリンクは nofollow にする
export default async function PerformerGenreLinks({ performerId }: { performerId: string }) {
  const genres = await getPerformerGenres(performerId);
  return (
    <LinkChips label="ジャンル別の作品" items={genres.slice(0, 30)
      .map((g) => ({ href: performerTagPath(performerId, g.tag_id), name: `${g.name}（${g.video_count}）`, nofollow: !g.indexable }))} />
  );
}
