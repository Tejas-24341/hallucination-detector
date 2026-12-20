import { useState } from 'react';

function trustBadgeColor(score) {
  const pct = Math.round((score ?? 0) * 100);
  if (pct > 80) return 'bg-green-700 text-green-100';
  if (pct >= 50) return 'bg-yellow-700 text-yellow-100';
  return 'bg-red-700 text-red-100';
}

export default function HistoryPanel({ history, onSelect, onClear }) {
  const [open, setOpen] = useState(true);

  return (
    <div
      className={`border-r border-slate-800 bg-slate-900/50 flex flex-col transition-all duration-300 ${
        open ? 'w-64' : 'w-10'
      }`}
    >
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="flex items-center justify-between px-3 py-3 border-b border-slate-800 text-xs font-semibold text-slate-400 hover:text-slate-200"
      >
        {open ? 'History' : '»'}
        {open && <span>«</span>}
      </button>

      {open && (
        <div className="flex-1 overflow-y-auto animate-slide-in">
          {history.length === 0 && (
            <p className="p-4 text-xs text-slate-500 text-center">No analyses yet</p>
          )}
          {history.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelect(item)}
              className="w-full text-left px-3 py-3 border-b border-slate-800/60 hover:bg-slate-800/60 transition-colors"
            >
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs text-slate-500">
                  {new Date(item.timestamp).toLocaleString()}
                </span>
                <span
                  className={`text-xs font-bold px-1.5 py-0.5 rounded ${trustBadgeColor(
                    item.original_trust_score ?? item.trust_score,
                  )}`}
                  title="Trust score (original answer)"
                >
                  {Math.round((item.original_trust_score ?? item.trust_score ?? 0) * 100)}%
                </span>
              </div>
              <p className="text-xs text-slate-300 truncate">{item.source_preview}</p>
              <p className="text-xs text-slate-500 truncate mt-0.5">{item.llm_preview}</p>
              <p className="text-xs text-red-400 mt-1">{item.hallucinated_count} hallucinated</p>
            </button>
          ))}
          {history.length > 0 && (
            <button
              type="button"
              onClick={onClear}
              className="w-full py-3 text-xs text-red-400 hover:bg-red-950/30 transition-colors"
            >
              Clear History
            </button>
          )}
        </div>
      )}
    </div>
  );
}
