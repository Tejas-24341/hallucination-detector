import { useMemo } from 'react';

function formatSentencePart(item) {
  const status = item.correction_status;
  if (status === 'removed_not_in_source') {
    return {
      type: 'removed',
      text: item.text,
      note: 'Removed: not supported by the source',
    };
  }
  if (status === 'error') {
    return {
      type: 'error',
      text: item.text,
      error: item.correction_error || 'Correction failed',
    };
  }
  if (status === 'corrected' && item.corrected_text) {
    return { type: 'corrected', text: item.corrected_text };
  }
  if (status === 'not_needed' || item.original_verdict === 'GROUNDED') {
    return { type: 'plain', text: item.text };
  }
  return { type: 'error', text: '', error: 'No verified correction is available; sentence omitted.' };
}

export default function CorrectedOutput({
  results,
  correctedOutput,
  detectionOnly,
  llmOutput,
}) {
  const displayText = useMemo(() => {
    if (detectionOnly) return null;
    if (correctedOutput && correctedOutput.trim()) return correctedOutput;
    return results
      .map((r) => formatSentencePart(r))
      .filter((part) => part.type === 'plain' || part.type === 'corrected')
      .map((part) => part.text)
      .filter(Boolean)
      .join(' ');
  }, [correctedOutput, detectionOnly, results]);

  const parts = useMemo(
    () => (detectionOnly ? [] : results.map((r) => ({ ...formatSentencePart(r), key: r.text }))),
    [detectionOnly, results],
  );

  if (!results.length) return null;

  if (detectionOnly) {
    return (
      <div className="rounded-xl border border-slate-700 bg-slate-900/80 p-4 text-sm text-slate-400">
        Detection only: corrections are turned off.
      </div>
    );
  }

  const copyText = async () => {
    if (displayText) await navigator.clipboard.writeText(displayText);
  };

  const downloadTxt = () => {
    const blob = new Blob([displayText || ''], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `corrected-output-${Date.now()}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const originalWords = (llmOutput || '').split(/\s+/).filter(Boolean).length;
  const correctedWords = (displayText || '').split(/\s+/).filter(Boolean).length;

  return (
    <div className="rounded-xl border border-slate-700 bg-slate-900/80 p-4 animate-fade-in">
      <div className="flex items-center justify-between mb-3">
        <h2 className="text-sm font-semibold text-slate-300">Corrected version</h2>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={copyText}
            className="rounded-lg border border-slate-600 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition-colors"
          >
            Copy corrected text
          </button>
          <button
            type="button"
            onClick={downloadTxt}
            className="rounded-lg border border-slate-600 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition-colors"
          >
            Download as .txt
          </button>
        </div>
      </div>

      <p className="text-xs text-slate-500 mb-3">
        {originalWords} words (original) → {correctedWords} words (corrected)
      </p>

      <div className="text-sm text-slate-200 leading-relaxed bg-slate-950/60 rounded-lg p-4 border border-slate-800 space-y-2">
        {displayText && <p>{displayText}</p>}
        {parts.filter((part) => part.type === 'removed' || part.type === 'error').map((part, i) => {
          if (part.type === 'removed') {
            return (
              <p key={`${i}-${part.text}`} className="text-slate-500">
                <span className="line-through">{part.text}</span>
                <span className="ml-2 text-xs text-red-300/90">{part.note}</span>
              </p>
            );
          }
          if (part.type === 'error') {
            return (
              <p key={`${i}-${part.text}`} className="text-red-300 bg-red-950/40 rounded p-2 text-xs">
                Correction error: {part.error}
              </p>
            );
          }
          if (part.type === 'corrected') {
            return (
              <p key={`${i}-${part.text}`} className="bg-yellow-900/30 rounded px-1">
                {part.text}
              </p>
            );
          }
          return <p key={`${i}-${part.text}`}>{part.text}</p>;
        })}
      </div>
    </div>
  );
}
