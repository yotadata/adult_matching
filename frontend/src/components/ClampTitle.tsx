'use client';

import { useState } from 'react';

/** 長い作品名は 2 行に折りたたむ。全文は HTML に残る */
export default function ClampTitle({ title }: { title: string }) {
  const [open, setOpen] = useState(false);

  return (
    <div className="mt-4">
      <h1 className={`text-base font-bold leading-snug ${open ? '' : 'line-clamp-2'}`}>{title}</h1>
      {title.length > 40 && (
        <button type="button" onClick={() => setOpen(!open)} aria-expanded={open} className="mt-1 text-xs text-[#8b949e]">
          {open ? '閉じる' : 'すべて表示'}
        </button>
      )}
    </div>
  );
}
