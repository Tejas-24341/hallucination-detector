import { useCallback, useEffect, useState } from 'react';
import ApiPlayground from './components/ApiPlayground';
import BenchmarkMode from './components/BenchmarkMode';
import CorrectedOutput from './components/CorrectedOutput';
import ExportReport from './components/ExportReport';
import HistoryPanel from './components/HistoryPanel';
import LLMInput from './components/LLMInput';
import SentenceAnnotation from './components/SentenceAnnotation';
import SourceInput from './components/SourceInput';
import TrustScore from './components/TrustScore';
import {
  clearHistory,
  exportFeedbackJson,
  loadHistory,
  saveHistoryEntry,
} from './utils/storage';

const API_BASE = import.meta.env.VITE_API_URL || '/api';

export default function App() {
  const [activeTab, setActiveTab] = useState('ui');
  const [benchmarkMode, setBenchmarkMode] = useState(false);
  const [sourceText, setSourceText] = useState('');
  const [sourceDocuments, setSourceDocuments] = useState([]);
  const [llmOutput, setLlmOutput] = useState('');
  const [results, setResults] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [afterCorrectionTrust, setAfterCorrectionTrust] = useState(null);
  const [originalTrustScore, setOriginalTrustScore] = useState(null);
  const [correctedOutput, setCorrectedOutput] = useState('');
  const [detectionOnly, setDetectionOnly] = useState(false);
  const [rawCounts, setRawCounts] = useState({
    hallucinated_count: 0,
    grounded_count: 0,
    unsupported_count: 0,
    total: 0,
  });
  const [geminiConfigured, setGeminiConfigured] = useState(true);
  const [error, setError] = useState(null);
  const [history, setHistory] = useState(() => loadHistory());
  const trustScore = afterCorrectionTrust ?? originalTrustScore;
  const filteredResults = results;
  const filteredCounts = rawCounts;

  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data && typeof data.gemini_configured === 'boolean') {
          setGeminiConfigured(data.gemini_configured);
        }
      })
      .catch(() => {});
  }, []);

  const handleStreamLine = useCallback((data) => {
    if (data.type === 'summary') {
      setAfterCorrectionTrust(data.overall_trust_score ?? null);
      setOriginalTrustScore(data.original_trust_score ?? null);
      setCorrectedOutput(data.corrected_output ?? '');
      setRawCounts({
        hallucinated_count: data.hallucinated_count,
        grounded_count: data.grounded_count,
        unsupported_count: data.unsupported_count ?? 0,
        total: data.total,
      });
      return;
    }

    if (data.type === 'sentence') {
      setResults((prev) => {
        const next = [...prev];
        const idx = data.index ?? next.length;
        next[idx] = { ...data };
        return next;
      });
    }
  }, []);

  const resetAnalysis = () => {
    setResults([]);
    setAfterCorrectionTrust(null);
    setOriginalTrustScore(null);
    setCorrectedOutput('');
    setRawCounts({ hallucinated_count: 0, grounded_count: 0, unsupported_count: 0, total: 0 });
    setError(null);
  };

  const parseStreamLine = (line) => {
    try {
      return JSON.parse(line);
    } catch {
      console.warn('Skipping invalid NDJSON line:', line.slice(0, 120));
      return null;
    }
  };

  const friendlyFetchError = (err) => {
    if (err?.name === 'TypeError' && String(err.message).includes('fetch')) {
      return 'Cannot reach the backend. Start the API on port 8000 and check VITE_API_URL.';
    }
    return err?.message || 'Analysis failed';
  };

  const saveToHistory = (finalTrust, finalCounts, originalTrust) => {
    const entry = {
      id: crypto.randomUUID(),
      timestamp: new Date().toISOString(),
      trust_score: finalTrust,
      original_trust_score: originalTrust,
      detection_only: detectionOnly,
      hallucinated_count: finalCounts.hallucinated_count,
      grounded_count: finalCounts.grounded_count,
      unsupported_count: finalCounts.unsupported_count,
      total: finalCounts.total,
      source_preview: sourceText.slice(0, 50),
      llm_preview: llmOutput.slice(0, 50),
      sourceText,
      llmOutput,
      sourceDocuments,
      results: [],
    };
    return entry;
  };

  const runStreamAnalyze = async () => {
    if (!llmOutput.trim()) {
      setError('Please enter LLM output to analyze.');
      return;
    }
    if (!sourceText.trim()) {
      setError('Please enter or upload a source document.');
      return;
    }

    resetAnalysis();
    setIsLoading(true);

    const collectedResults = [];
    let finalTrust = null;
    let finalOriginalTrust = null;
    let finalCorrectedOutput = null;
    let finalCounts = rawCounts;

    try {
      const response = await fetch(`${API_BASE}/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          llm_output: llmOutput,
          source_text: sourceText,
          source_documents: sourceDocuments.length ? sourceDocuments : undefined,
          stream: true,
          rewrite: !detectionOnly,
        }),
      });

      if (!response.ok) {
        const detail = await response.text().catch(() => '');
        throw new Error(
          detail ? `Analysis failed (${response.status}): ${detail.slice(0, 200)}` : `Analysis failed: ${response.status}`,
        );
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';
        for (const line of lines) {
          if (line.trim()) {
            const data = parseStreamLine(line);
            if (!data) continue;
            handleStreamLine(data);
            if (data.type === 'sentence') collectedResults.push(data);
            if (data.type === 'summary') {
              finalTrust = data.overall_trust_score;
              finalOriginalTrust = data.original_trust_score;
              finalCorrectedOutput = data.corrected_output ?? '';
              finalCounts = {
                hallucinated_count: data.hallucinated_count,
                grounded_count: data.grounded_count,
                unsupported_count: data.unsupported_count ?? 0,
                total: data.total,
              };
            }
          }
        }
      }

      if (buffer.trim()) {
        const data = parseStreamLine(buffer);
        if (data) {
          handleStreamLine(data);
          if (data.type === 'sentence') collectedResults.push(data);
          if (data.type === 'summary') {
            finalTrust = data.overall_trust_score;
            finalOriginalTrust = data.original_trust_score;
            finalCorrectedOutput = data.corrected_output ?? '';
            finalCounts = {
              hallucinated_count: data.hallucinated_count,
              grounded_count: data.grounded_count,
              unsupported_count: data.unsupported_count ?? 0,
              total: data.total,
            };
          }
        }
      }

      const entry = saveToHistory(
        finalTrust ?? trustScore,
        finalCounts,
        finalOriginalTrust ?? originalTrustScore,
      );
      entry.results = collectedResults.map((r) => ({
        text: r.text,
        verdict: r.verdict,
        original_verdict: r.original_verdict,
        confidence: r.confidence,
        risk_score: r.risk_score,
        original_risk_score: r.original_risk_score,
        source_chunk: r.source_chunk,
        source_label: r.source_label,
        evidence_relation: r.evidence_relation,
        evidence_sentence: r.evidence_sentence,
        retrieval_similarity: r.retrieval_similarity,
        nli_probs: r.nli_probs,
        correction_status: r.correction_status,
        corrected_text: r.corrected_text,
        correction_error: r.correction_error,
        final_text: r.final_text,
        rewritten: r.rewritten,
      }));
      entry.corrected_output = finalCorrectedOutput ?? '';
      setHistory(saveHistoryEntry(entry));
    } catch (err) {
      setError(friendlyFetchError(err));
    } finally {
      setIsLoading(false);
    }
  };

  const handleHistorySelect = (item) => {
    setSourceText(item.sourceText || '');
    setLlmOutput(item.llmOutput || '');
    setSourceDocuments(item.sourceDocuments || []);
    setResults(item.results || []);
    setAfterCorrectionTrust(item.trust_score ?? null);
    setOriginalTrustScore(item.original_trust_score ?? null);
    setCorrectedOutput(item.corrected_output ?? '');
    setDetectionOnly(Boolean(item.detection_only));
    setRawCounts({
      hallucinated_count: item.hallucinated_count ?? 0,
      grounded_count: item.grounded_count ?? 0,
      unsupported_count: item.unsupported_count ?? 0,
      total: item.total ?? 0,
    });
    setError(null);
    setActiveTab('ui');
  };

  const handleClearHistory = () => {
    setHistory(clearHistory());
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#0d1117]">
      <header className="border-b border-slate-800 bg-slate-900/90 px-6 py-4">
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div>
            <h1 className="text-xl font-bold text-white">Hallucination Detector</h1>
            <p className="text-sm text-slate-400 mt-0.5">
              Ground LLM claims against source documents with NLI + retrieval
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setBenchmarkMode(!benchmarkMode)}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                benchmarkMode
                  ? 'bg-yellow-700 text-yellow-100'
                  : 'border border-slate-600 bg-slate-800 text-slate-300 hover:bg-slate-700'
              }`}
            >
              Benchmark Mode
            </button>
            <div className="flex rounded-lg border border-slate-700 overflow-hidden">
              <button
                type="button"
                onClick={() => setActiveTab('ui')}
                className={`px-3 py-1.5 text-xs font-semibold transition-colors ${
                  activeTab === 'ui'
                    ? 'bg-indigo-600 text-white'
                    : 'bg-slate-800 text-slate-400 hover:bg-slate-700'
                }`}
              >
                UI Mode
              </button>
              <button
                type="button"
                onClick={() => setActiveTab('playground')}
                className={`px-3 py-1.5 text-xs font-semibold transition-colors ${
                  activeTab === 'playground'
                    ? 'bg-indigo-600 text-white'
                    : 'bg-slate-800 text-slate-400 hover:bg-slate-700'
                }`}
              >
                API Playground
              </button>
            </div>
          </div>
        </div>
        {!geminiConfigured && !detectionOnly && (
          <div className="mt-3 rounded-lg border border-amber-700 bg-amber-950/50 px-3 py-2 text-xs text-amber-200" role="status">
            Gemini is not configured. Rewrite mode will report correction errors; enable Detection only to analyze without corrections.
          </div>
        )}
      </header>

      <BenchmarkMode active={benchmarkMode} />

      {activeTab === 'playground' ? (
        <ApiPlayground />
      ) : (
        <div className="flex-1 flex min-h-0">
          <HistoryPanel
            history={history}
            onSelect={handleHistorySelect}
            onClear={handleClearHistory}
          />

          <main className="flex-1 grid grid-cols-1 lg:grid-cols-2 gap-0 min-h-0">
            <section className="border-r border-slate-800 p-6 flex flex-col gap-6 overflow-y-auto">
              <SourceInput
                sourceText={sourceText}
                setSourceText={setSourceText}
                sourceDocuments={sourceDocuments}
                setSourceDocuments={setSourceDocuments}
                disabled={isLoading}
              />
              <LLMInput
                llmOutput={llmOutput}
                setLlmOutput={setLlmOutput}
                onAnalyze={runStreamAnalyze}
                isLoading={isLoading}
                detectionOnly={detectionOnly}
                setDetectionOnly={setDetectionOnly}
              />
              {error && (
                <div
                  className="text-sm text-red-200 bg-red-950/50 border border-red-700 rounded-xl p-3"
                  role="alert"
                >
                  <p className="font-semibold text-red-300">Analysis error</p>
                  <p className="mt-1 text-red-200/90">{error}</p>
                </div>
              )}
            </section>

            <section className="p-6 flex flex-col gap-4 overflow-y-auto bg-slate-900/30">
              <div className="flex items-center justify-between flex-wrap gap-2">
                <h2 className="text-sm font-semibold text-slate-300">Results</h2>
                <div className="flex items-center gap-2 flex-wrap">
                  <ExportReport
                    results={filteredResults}
                    trustScore={trustScore}
                    counts={filteredCounts}
                    sourceText={sourceText}
                    llmOutput={llmOutput}
                    correctedOutput={detectionOnly ? '' : correctedOutput}
                  />
                  <button
                    type="button"
                    onClick={exportFeedbackJson}
                    className="rounded-lg border border-slate-600 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition-colors"
                  >
                    Export Feedback
                  </button>
                </div>
              </div>

              {originalTrustScore !== null && (
                <TrustScore
                  originalTrustScore={originalTrustScore}
                  afterCorrectionScore={afterCorrectionTrust}
                  hallucinated_count={filteredCounts.hallucinated_count}
                  grounded_count={filteredCounts.grounded_count}
                  unsupported_count={filteredCounts.unsupported_count}
                  total={filteredCounts.total}
                />
              )}

              {isLoading && results.length === 0 && (
                <div className="flex items-center justify-center py-16 text-slate-400 animate-fade-in">
                  <div className="animate-pulse text-center">
                    <p className="text-lg font-medium">Analyzing sentences...</p>
                    <p className="text-sm mt-1">Loading models and running NLI checks</p>
                  </div>
                </div>
              )}

              {filteredResults.length > 0 && (
                <div className="space-y-3">
                  <h2 className="text-sm font-semibold text-slate-300">
                    Sentence Annotations ({filteredResults.length})
                  </h2>
                  {filteredResults.map((r, i) => (
                    <SentenceAnnotation key={`${i}-${r.text?.slice(0, 20)}`} {...r} />
                  ))}
                </div>
              )}

              {filteredResults.length > 0 && (
                <CorrectedOutput
                  results={filteredResults}
                  correctedOutput={correctedOutput}
                  detectionOnly={detectionOnly}
                  llmOutput={llmOutput}
                />
              )}

              {!isLoading && results.length === 0 && originalTrustScore === null && (
                <div className="flex items-center justify-center py-16 text-slate-500 text-center">
                  <p>Run analysis to see sentence-level grounding results here.</p>
                </div>
              )}
            </section>
          </main>
        </div>
      )}
    </div>
  );
}
