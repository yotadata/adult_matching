import { supabase } from '@/lib/supabase';
import { getVideoFacts, type VideoFactsContext } from '@/lib/pageFacts';

/** 作品の紹介の文 */
export default async function VideoFacts({ context }: { context: VideoFactsContext }) {
  const facts = await getVideoFacts(supabase, context);
  if (facts.length === 0) return null;
  return (
    <div>
      <h2 className="mb-2 text-base font-bold text-[#e6edf3]">この作品について</h2>
      <p className="text-sm leading-relaxed text-[#8b949e]">{facts.join('')}</p>
    </div>
  );
}
