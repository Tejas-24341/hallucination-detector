import { useRef, useState } from 'react';

const API_BASE = import.meta.env.VITE_API_URL || '/api';
const LABELS = ['GROUNDED', 'HALLUCINATED', 'UNSUPPORTED'];

function computeMetrics(results) {
  const matrix = {};
  LABELS.forEach((t) => {
    matrix[t] = {};
    LABELS.forEach((p) => {
      matrix[t][p] = 0;
    });
  });

  results.forEach(({ true_label, predicted }) => {
    if (matrix[true_label] && matrix[true_label][predicted] !== undefined) {
      matrix[true_label][predicted] += 1;
    }
  });

  const perClass = {};
  let macroPrecision = 0;
  let macroRecall = 0;
  let macroF1 = 0;

  LABELS.forEach((label) => {
    let tp = matrix[label][label];
    let fp = 0;
    let fn = 0;

    LABELS.forEach((other) => {
      if (other !== label) {
        fp += matrix[other][label];
        fn += matrix[label][other];
      }
    });

    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    perClass[label] = { precision, recall, f1, tp, fp, fn };
    macroPrecision += precision;
    macroRecall += recall;
    macroF1 += f1;
  });

  const n = LABELS.length;
  const total = results.length;
  const correct = results.filter((r) => r.true_label === r.predicted).length;
  const accuracy = total > 0 ? correct / total : 0;

  return {
    matrix,
    perClass,
    macroPrecision: macroPrecision / n,
    macroRecall: macroRecall / n,
    macroF1: macroF1 / n,
    accuracy,
    total,
    correct,
  };
}

function matrixColor(value, max) {
  if (max === 0) return 'bg-slate-800';
  const intensity = value / max;
  if (intensity > 0.7) return 'bg-indigo-600';
  if (intensity > 0.4) return 'bg-indigo-800';
  if (intensity > 0) return 'bg-indigo-950';
  return 'bg-slate-800';
}

export default function BenchmarkMode({ active }) {
  const fileRef = useRef(null);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState(0);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);

  const runBenchmark = async (examples) => {
    setRunning(true);
    setError(null);
    setResults(null);
    const predictions = [];

    for (let i = 0; i < examples.length; i++) {
      const ex = examples[i];
      setProgress(Math.round(((i + 1) / examples.length) * 100));

      try {
        const response = await fetch(`${API_BASE}/analyze`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            llm_output: ex.sentence,
            source_text: ex.source,
            stream: false,
          }),
        });

        if (!response.ok) throw new Error(`Request failed: ${response.status}`);

        const data = await response.json();
        const predicted = data.sentences?.[0]?.verdict || 'UNSUPPORTED';
        predictions.push({
          sentence: ex.sentence,
          source: ex.source,
          true_label: ex.true_label,
          predicted,
          confidence: data.sentences?.[0]?.confidence ?? 0,
        });
      } catch (err) {
        setError(err.message || 'Benchmark failed');
        setRunning(false);
        return;
      }
    }

    setResults({ predictions, metrics: computeMetrics(predictions) });
    setRunning(false);
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    try {
      const text = await file.text();
      const examples = JSON.parse(text);
      if (!Array.isArray(examples)) throw new Error('JSON must be an array');
      await runBenchmark(examples);
    } catch (err) {
      setError(err.message || 'Invalid benchmark file');
    } finally {
      if (fileRef.current) fileRef.current.value = '';
    }
  };

  if (!active) return null;

  const maxCell = results
    ? Math.max(
        ...LABELS.flatMap((t) => LABELS.map((p) => results.metrics.matrix[t][p])),
        1,
      )
    : 1;

  return (
    <div className="border-b border-slate-800 bg-slate-900/60 px-6 py-4 animate-fade-in">
      <div className="flex items-center gap-4 flex-wrap">
        <input
          ref={fileRef}
          type="file"
          accept="application/json"
          className="hidden"
          onChange={handleFileUpload}
        />
        <button
          type="button"
          onClick={() => fileRef.current?.click()}
          disabled={running}
          className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50 transition-colors"
        >
          {running ? `Running... ${progress}%` : 'Upload Benchmark JSON'}
        </button>
        <p className="text-xs text-slate-500">
          Format: [{'{'}sentence, source, true_label{'}'}]
        </p>
      </div>

      {error && (
        <p className="mt-3 text-sm text-red-400 bg-red-950/40 border border-red-800 rounded-lg p-3">
          {error}
        </p>
      )}

      {results && (
        <div className="mt-4 space-y-4">
          <div className="rounded-xl border border-slate-700 bg-slate-900/80 p-4">
            <h3 className="text-sm font-semibold text-slate-300 mb-2">Benchmark Results</h3>
            <p className="text-lg text-indigo-300 font-bold">
              Your model achieved {Math.round(results.metrics.macroPrecision * 100)}% precision on
              this benchmark
            </p>
            <p className="text-xs text-slate-500 mt-1">
              {results.metrics.correct}/{results.metrics.total} correct (
              {Math.round(results.metrics.accuracy * 100)}% accuracy)
            </p>
            <div className="grid grid-cols-3 gap-3 mt-3 text-xs">
              <div className="rounded-lg bg-slate-800 p-2 text-center">
                <p className="text-slate-400">Macro Precision</p>
                <p className="text-lg font-bold text-white">
                  {Math.round(results.metrics.macroPrecision * 100)}%
                </p>
              </div>
              <div className="rounded-lg bg-slate-800 p-2 text-center">
                <p className="text-slate-400">Macro Recall</p>
                <p className="text-lg font-bold text-white">
                  {Math.round(results.metrics.macroRecall * 100)}%
                </p>
              </div>
              <div className="rounded-lg bg-slate-800 p-2 text-center">
                <p className="text-slate-400">Macro F1</p>
                <p className="text-lg font-bold text-white">
                  {Math.round(results.metrics.macroF1 * 100)}%
                </p>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-700 bg-slate-900/80 p-4">
            <h3 className="text-sm font-semibold text-slate-300 mb-3">Confusion Matrix</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr>
                    <th className="p-2 text-slate-500">True \ Pred</th>
                    {LABELS.map((l) => (
                      <th key={l} className="p-2 text-slate-400">
                        {l}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {LABELS.map((trueLabel) => (
                    <tr key={trueLabel}>
                      <td className="p-2 text-slate-400 font-medium">{trueLabel}</td>
                      {LABELS.map((predLabel) => {
                        const val = results.metrics.matrix[trueLabel][predLabel];
                        return (
                          <td key={predLabel} className="p-1">
                            <div
                              className={`rounded-lg p-2 text-center font-bold text-white ${matrixColor(val, maxCell)}`}
                            >
                              {val}
                            </div>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="rounded-xl border border-slate-700 bg-slate-900/80 p-4">
            <h3 className="text-sm font-semibold text-slate-300 mb-3">Per-Class Metrics</h3>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              {LABELS.map((label) => {
                const m = results.metrics.perClass[label];
                return (
                  <div key={label} className="rounded-lg bg-slate-800 p-3 text-xs">
                    <p className="font-semibold text-slate-300 mb-1">{label}</p>
                    <p className="text-slate-400">Precision: {Math.round(m.precision * 100)}%</p>
                    <p className="text-slate-400">Recall: {Math.round(m.recall * 100)}%</p>
                    <p className="text-slate-400">F1: {Math.round(m.f1 * 100)}%</p>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
