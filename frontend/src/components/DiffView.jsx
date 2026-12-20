import DiffMatchPatch from 'diff-match-patch';

const dmp = new DiffMatchPatch();

function wordDiffs(original, rewritten) {
  const a = original.replace(/\s+/g, '\n');
  const b = rewritten.replace(/\s+/g, '\n');
  const diffs = dmp.diff_main(a, b);
  dmp.diff_cleanupSemantic(diffs);
  return diffs;
}

function renderSide(original, rewritten, side) {
  const diffs = wordDiffs(original, rewritten);
  const parts = [];

  diffs.forEach(([op, text], i) => {
    const display = text.replace(/\n/g, ' ');
    if (!display) return;

    if (side === 'left') {
      if (op === DiffMatchPatch.DIFF_DELETE) {
        parts.push(
          <span key={i} className="bg-red-900/80 text-red-200 rounded px-0.5">
            {display}
          </span>,
        );
      } else if (op === DiffMatchPatch.DIFF_EQUAL) {
        parts.push(<span key={i}>{display}</span>);
      }
    } else if (side === 'right') {
      if (op === DiffMatchPatch.DIFF_INSERT) {
        parts.push(
          <span key={i} className="bg-green-900/80 text-green-200 rounded px-0.5">
            {display}
          </span>,
        );
      } else if (op === DiffMatchPatch.DIFF_EQUAL) {
        parts.push(<span key={i}>{display}</span>);
      }
    }
  });

  return parts;
}

export default function DiffView({ original, rewritten, status, correctionError }) {
  if (status === 'removed_not_in_source') {
    return (
      <p className="text-sm text-red-300">
        <span className="line-through">{original}</span>
        <span className="ml-2 text-xs">Removed: not supported by the source</span>
      </p>
    );
  }
  if (status === 'error') {
    return (
      <p className="rounded border border-red-700 bg-red-950/50 p-2 text-xs text-red-200" role="alert">
        Correction error: {correctionError || 'Correction failed'}
      </p>
    );
  }
  if (status && status !== 'corrected') return null;
  if (!original || !rewritten || original === rewritten) {
    return null;
  }

  return (
    <div className="rounded-xl border border-slate-700 overflow-hidden">
      <h3 className="text-xs font-semibold text-slate-400 px-3 py-2 bg-slate-800/80 border-b border-slate-700 uppercase tracking-wide">
        Side-by-Side Correction
      </h3>
      <div className="grid grid-cols-1 md:grid-cols-2 divide-y md:divide-y-0 md:divide-x divide-slate-700">
        <div className="p-3 bg-red-950/30">
          <p className="text-xs font-semibold text-red-400 mb-2 uppercase">Original</p>
          <p className="text-sm text-slate-200 leading-relaxed">{renderSide(original, rewritten, 'left')}</p>
        </div>
        <div className="p-3 bg-green-950/30">
          <p className="text-xs font-semibold text-green-400 mb-2 uppercase">Rewritten</p>
          <p className="text-sm text-slate-200 leading-relaxed">{renderSide(original, rewritten, 'right')}</p>
        </div>
      </div>
      <div className="px-3 py-2 bg-slate-900/50 border-t border-slate-700 flex gap-4 text-xs text-slate-500">
        <span>
          <span className="inline-block w-3 h-3 bg-red-900/80 rounded mr-1 align-middle" />
          deleted
        </span>
        <span>
          <span className="inline-block w-3 h-3 bg-green-900/80 rounded mr-1 align-middle" />
          added
        </span>
      </div>
    </div>
  );
}
