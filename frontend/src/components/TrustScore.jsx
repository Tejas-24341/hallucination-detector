export default function TrustScore({
  originalTrustScore,
  afterCorrectionScore,
  hallucinated_count,
  grounded_count,
  unsupported_count = 0,
  total,
}) {
  const headline = originalTrustScore ?? 0;
  const pct = Math.round(headline * 100);
  const afterPct =
    afterCorrectionScore != null ? Math.round(afterCorrectionScore * 100) : null;

  const circumference = 2 * Math.PI * 54;
  const offset = circumference - (pct / 100) * circumference;

  let ringColor = 'stroke-red-500';
  let textColor = 'text-red-400';
  if (pct > 80) {
    ringColor = 'stroke-green-500';
    textColor = 'text-green-400';
  } else if (pct >= 50) {
    ringColor = 'stroke-yellow-500';
    textColor = 'text-yellow-400';
  }

  return (
    <div className="flex flex-col items-center gap-4 p-4 rounded-xl border border-slate-700 bg-slate-900/80">
      <h3 className="text-sm font-semibold text-slate-300 uppercase tracking-wide">
        Trust score (original answer)
      </h3>

      <div className="relative w-36 h-36">
        <svg className="w-full h-full -rotate-90" viewBox="0 0 120 120">
          <circle
            cx="60"
            cy="60"
            r="54"
            fill="none"
            stroke="currentColor"
            strokeWidth="8"
            className="text-slate-800"
          />
          <circle
            cx="60"
            cy="60"
            r="54"
            fill="none"
            strokeWidth="8"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={offset}
            className={`${ringColor} transition-all duration-700`}
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <span className={`text-3xl font-bold ${textColor}`}>{pct}%</span>
        </div>
      </div>

      {afterPct != null && (
        <p className="text-xs text-slate-400">
          After correction:{' '}
          <span className="font-semibold text-slate-200">{afterPct}%</span>
        </p>
      )}

      <div className="grid grid-cols-3 gap-3 w-full text-center text-xs">
        <div className="rounded-lg bg-green-950/50 p-2 border border-green-800/40">
          <p className="text-green-400 font-bold text-lg">{grounded_count}</p>
          <p className="text-slate-400">Grounded</p>
        </div>
        <div className="rounded-lg bg-red-950/50 p-2 border border-red-800/40">
          <p className="text-red-400 font-bold text-lg">{hallucinated_count}</p>
          <p className="text-slate-400">Hallucinated</p>
        </div>
        <div className="rounded-lg bg-yellow-950/50 p-2 border border-yellow-800/40">
          <p className="text-yellow-400 font-bold text-lg">{unsupported_count}</p>
          <p className="text-slate-400">Unsupported</p>
        </div>
      </div>

      {total > 0 && (
        <p className="text-xs text-slate-500">{total} sentence{total !== 1 ? 's' : ''} analyzed</p>
      )}
    </div>
  );
}
