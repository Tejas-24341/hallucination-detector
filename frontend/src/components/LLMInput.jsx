export default function LLMInput({
  llmOutput,
  setLlmOutput,
  onAnalyze,
  isLoading,
  detectionOnly,
  setDetectionOnly,
}) {
  return (
    <div className="flex flex-col gap-2 h-full">
      <label className="text-sm font-semibold text-slate-300">LLM Output to Verify</label>
      <textarea
        className="flex-1 min-h-[200px] w-full rounded-lg border border-slate-700 bg-slate-900 p-3 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 resize-none"
        placeholder="Paste the LLM-generated text to analyze for hallucinations..."
        value={llmOutput}
        onChange={(e) => setLlmOutput(e.target.value)}
        disabled={isLoading}
      />
      <label className="flex items-center gap-2 text-sm text-slate-300 cursor-pointer select-none">
        <input
          type="checkbox"
          checked={detectionOnly}
          onChange={(e) => setDetectionOnly(e.target.checked)}
          disabled={isLoading}
          className="rounded border-slate-600 bg-slate-900 text-indigo-600 focus:ring-indigo-500"
        />
        Detection only (no rewrite)
      </label>
      <button
        type="button"
        onClick={onAnalyze}
        disabled={isLoading}
        className="rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
      >
        {isLoading ? 'Analyzing...' : 'Analyze'}
      </button>
    </div>
  );
}
