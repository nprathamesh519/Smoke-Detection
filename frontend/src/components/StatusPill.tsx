import React from 'react';

export type PillTone = 'success' | 'info' | 'warning' | 'neutral' | 'error';

const TONE_CLASSES: Record<PillTone, string> = {
  success: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  info: 'bg-blue-50 text-blue-700 border-blue-200',
  warning: 'bg-amber-50 text-amber-800 border-amber-200',
  neutral: 'bg-slate-100 text-slate-700 border-slate-200',
  error: 'bg-rose-50 text-rose-700 border-rose-200',
};

const DOT_CLASSES: Record<PillTone, string> = {
  success: 'bg-emerald-500',
  info: 'bg-blue-500',
  warning: 'bg-amber-500',
  neutral: 'bg-slate-400',
  error: 'bg-rose-500',
};

export const StatusPill: React.FC<{
  label: string;
  tone?: PillTone;
  className?: string;
}> = ({ label, tone = 'neutral', className = '' }) => (
  <span
    className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium ${TONE_CLASSES[tone]} ${className}`}
  >
    <span className={`h-2 w-2 rounded-full ${DOT_CLASSES[tone]}`} />
    {label}
  </span>
);
