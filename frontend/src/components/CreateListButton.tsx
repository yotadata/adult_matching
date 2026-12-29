'use client';

import { useRouter } from 'next/navigation';
import { openMyLists } from '@/lib/myLists';
import { trackEvent } from '@/lib/analytics';

type Props = {
  className: string;
  eventName?: string;
  children: React.ReactNode;
};

export default function CreateListButton({ className, eventName, children }: Props) {
  const router = useRouter();
  return (
    <button
      type="button"
      className={className}
      onClick={() => {
        if (eventName) trackEvent(eventName);
        openMyLists((url) => router.push(url));
      }}
    >
      {children}
    </button>
  );
}
