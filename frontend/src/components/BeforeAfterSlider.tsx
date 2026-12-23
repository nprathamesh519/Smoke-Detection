import React, { useState } from 'react';

interface BeforeAfterSliderProps {
  originalSrc: string;
  enhancedSrc: string;
  originalLabel?: string;
  enhancedLabel?: string;
  alt?: string;
}

export const BeforeAfterSlider: React.FC<BeforeAfterSliderProps> = ({
  originalSrc,
  enhancedSrc,
  originalLabel = 'Original',
  enhancedLabel = 'AI Enhanced',
  alt = 'Video comparison frame',
}) => {
  const [splitPct, setSplitPct] = useState(50);

  return (
    <div className="space-y-3">
      <div className="relative w-full overflow-hidden rounded-2xl border border-slate-200 bg-slate-100 select-none aspect-video">
        <img
          src={enhancedSrc}
          alt={`${alt} - ${enhancedLabel}`}
          className="h-full w-full object-contain bg-slate-950/5"
        />
        <div
          className="absolute inset-0 overflow-hidden"
          style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
        >
          <img
            src={originalSrc}
            alt={`${alt} - ${originalLabel}`}
            className="h-full w-full object-contain bg-slate-950/5"
          />
        </div>

        {/* Divider line */}
        <div
          className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-white shadow-[0_0_8px_rgba(15,23,42,0.45)]"
          style={{ left: `${splitPct}%` }}
        >
          <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-blue-600 px-2 py-1 text-[10px] font-bold text-white shadow">
            {splitPct}%
          </div>
        </div>

        <span className="absolute top-3 left-3 rounded-lg bg-slate-900/75 px-2.5 py-1 text-xs font-semibold text-white">
          {originalLabel}
        </span>
        <span className="absolute top-3 right-3 rounded-lg bg-blue-600/90 px-2.5 py-1 text-xs font-semibold text-white">
          {enhancedLabel}
        </span>
      </div>

      <div className="flex items-center gap-3 px-1">
        <span className="text-xs font-medium text-slate-600 whitespace-nowrap">
          {originalLabel}
        </span>
        <input
          type="range"
          min={0}
          max={100}
          value={splitPct}
          onChange={(e) => setSplitPct(Number(e.target.value))}
          aria-label="Before and after split position"
          className="w-full accent-blue-600 cursor-pointer"
        />
        <span className="text-xs font-medium text-blue-700 whitespace-nowrap">
          {enhancedLabel}
        </span>
      </div>
    </div>
  );
};
