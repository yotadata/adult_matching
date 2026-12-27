'use client';

import Link from 'next/link';
import { trackEvent } from '@/lib/analytics';

type Props = {
  href: string;
  videoId: string;
  source?: string;
  placement?: string;
};

export default function FanzaLinkButton({ href, videoId, source = 'video_page', placement = 'video_detail_main' }: Props) {
  return (
    <Link
      data-aff-placement={placement}
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      onClick={() => trackEvent('fanza_link_click', { video_id: videoId, source })}
      className="block w-full text-center bg-amber-500 hover:bg-amber-400 text-white font-bold rounded-lg py-3.5 text-base transition-colors"
    >
      全編を見る
    </Link>
  );
}
