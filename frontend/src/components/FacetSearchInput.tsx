'use client';

import { useEffect, useRef, useState } from 'react';
import { Loader2, X } from 'lucide-react';
import { supabase } from '@/lib/supabase';

export type FacetOption = { id?: string; name: string };
export type FacetCategory = 'tag' | 'performer' | 'maker' | 'series';

export interface FacetSearchInputProps {
  category: FacetCategory;
  label: string;
  placeholder: string;
  selected: FacetOption | null;
  onSelect: (option: FacetOption | null) => void;
  debounceMs?: number;
}

export default function FacetSearchInput({
  category,
  label,
  placeholder,
  selected,
  onSelect,
  debounceMs = 350,
}: FacetSearchInputProps) {
  const [inputValue, setInputValue] = useState('');
  const [suggestions, setSuggestions] = useState<FacetOption[]>([]);
  const [isOpen, setIsOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const blurTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    if (debounceRef.current) clearTimeout(debounceRef.current);
    if (inputValue.trim().length === 0) {
      setSuggestions([]);
      setLoading(false);
      return;
    }
    setLoading(true);
    debounceRef.current = setTimeout(async () => {
      const { data } = await supabase.rpc('search_suggestions', {
        p_category: category,
        p_query: inputValue.trim(),
        p_limit: 8,
      });
      setSuggestions((data as FacetOption[] | null) ?? []);
      setLoading(false);
    }, debounceMs);
    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current);
    };
  }, [inputValue, category, debounceMs]);

  useEffect(() => {
    return () => {
      if (blurTimerRef.current) clearTimeout(blurTimerRef.current);
    };
  }, []);

  const showDropdown = () => {
    if (blurTimerRef.current) clearTimeout(blurTimerRef.current);
    setIsOpen(true);
  };

  const hideDropdown = () => {
    blurTimerRef.current = setTimeout(() => setIsOpen(false), 150);
  };

  const handleSelect = (option: FacetOption) => {
    onSelect(option);
    setInputValue('');
    setSuggestions([]);
    setIsOpen(false);
  };

  return (
    <div className="space-y-1">
      <label className="text-[11px] text-[#8b949e] font-bold">{label}</label>
      {selected ? (
        <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-violet-600/20 border border-violet-500/40 text-xs text-violet-200 w-fit">
          {selected.name}
          <button onClick={() => onSelect(null)} className="hover:text-white">
            <X size={12} />
          </button>
        </div>
      ) : (
        <div className="relative">
          <input
            type="text"
            value={inputValue}
            onChange={(e) => setInputValue(e.target.value)}
            onFocus={showDropdown}
            onBlur={hideDropdown}
            placeholder={placeholder}
            className="w-full bg-[#161b22] border border-[#30363d] rounded-lg px-3 py-2 text-sm text-[#e6edf3] placeholder-[#484f58] outline-none focus:border-violet-500/50"
          />
          {loading && (
            <Loader2 size={13} className="absolute right-3 top-1/2 -translate-y-1/2 text-violet-400 animate-spin" />
          )}
          {isOpen && inputValue.trim().length > 0 && (
            <div className="absolute inset-x-0 top-full mt-1 z-20 rounded-lg border border-[#30363d] bg-[#161b22] shadow-xl max-h-48 overflow-auto">
              {suggestions.length === 0 && !loading ? (
                <p className="px-3 py-2 text-xs text-[#656d76]">該当する候補がありません</p>
              ) : (
                suggestions.map((opt) => (
                  <button
                    key={opt.id ?? opt.name}
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => handleSelect(opt)}
                    className="w-full text-left px-3 py-1.5 text-sm text-[#e6edf3] hover:bg-white/5 truncate"
                  >
                    {opt.name}
                  </button>
                ))
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
