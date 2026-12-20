import { useState } from 'react';
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter';
import { vscDarkPlus } from 'react-syntax-highlighter/dist/esm/styles/prism';

const API_BASE = import.meta.env.VITE_API_URL || '/api';

const PRESETS = {
  'Apple Example': {
    llm_output:
      'Apple was founded by Steve Jobs in 1976 in Cupertino. The company primarily manufactures automobiles and electric trains.',
    source_text:
      'Apple Inc. was founded by Steve Jobs, Steve Wozniak, and Ronald Wayne in 1976. The company is headquartered in Cupertino, California and designs consumer electronics, software, and online services.',
    stream: false,
  },
  'Climate Example': {
    llm_output:
      'Global temperatures have risen by approximately 1.1 degrees Celsius since pre-industrial times. Arctic sea ice has declined by 13 percent per decade. Climate change is caused entirely by volcanic activity.',
    source_text:
      'Global mean surface temperature has increased by about 1.1°C above pre-industrial levels. Arctic sea ice extent has declined at a rate of roughly 13 percent per decade. Human activities, especially greenhouse gas emissions, are the dominant cause of observed warming.',
    stream: false,
  },
  'Medical Example': {
    llm_output:
      'Type 2 diabetes is characterized by insulin resistance and high blood sugar. Lifestyle changes and metformin are common first-line treatments. The condition is always cured permanently within two weeks of diagnosis.',
    source_text:
      'Type 2 diabetes involves insulin resistance and elevated blood glucose levels. Initial management typically includes lifestyle modification and metformin. Diabetes is a chronic condition requiring ongoing management rather than a rapid permanent cure.',
    stream: false,
  },
};

export default function ApiPlayground() {
  const [requestBody, setRequestBody] = useState(
    JSON.stringify(PRESETS['Apple Example'], null, 2),
  );
  const [response, setResponse] = useState(null);
  const [responseTime, setResponseTime] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);
  const [preset, setPreset] = useState('Apple Example');

  const sendRequest = async () => {
    setLoading(true);
    setError(null);
    setResponse(null);

    try {
      const body = JSON.parse(requestBody);
      const start = performance.now();
      const res = await fetch(`${API_BASE}/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const elapsed = Math.round(performance.now() - start);
      setResponseTime(elapsed);

      if (!res.ok) {
        const text = await res.text();
        throw new Error(`HTTP ${res.status}: ${text}`);
      }

      if (body.stream) {
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        const lines = [];
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const parts = buffer.split('\n');
          buffer = parts.pop() || '';
          parts.forEach((line) => {
            if (line.trim()) lines.push(JSON.parse(line));
          });
        }
        if (buffer.trim()) lines.push(JSON.parse(buffer));
        setResponse(lines);
      } else {
        setResponse(await res.json());
      }
    } catch (err) {
      setError(err.message || 'Request failed');
    } finally {
      setLoading(false);
    }
  };

  const copyText = async (text) => {
    await navigator.clipboard.writeText(text);
  };

  const applyPreset = (name) => {
    setPreset(name);
    setRequestBody(JSON.stringify(PRESETS[name], null, 2));
  };

  return (
    <div className="flex-1 grid grid-cols-1 lg:grid-cols-2 gap-0 min-h-0">
      <section className="border-r border-slate-800 p-6 flex flex-col gap-4 overflow-y-auto">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-300">Request</h2>
          <select
            value={preset}
            onChange={(e) => applyPreset(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200"
          >
            {Object.keys(PRESETS).map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </div>

        <textarea
          className="flex-1 min-h-[300px] w-full rounded-xl border border-slate-700 bg-slate-900 p-3 text-sm font-mono text-slate-100 focus:border-indigo-500 focus:outline-none resize-none"
          value={requestBody}
          onChange={(e) => setRequestBody(e.target.value)}
        />

        <div className="flex gap-2">
          <button
            type="button"
            onClick={sendRequest}
            disabled={loading}
            className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50 transition-colors"
          >
            {loading ? 'Sending...' : 'Send Request'}
          </button>
          <button
            type="button"
            onClick={() => copyText(requestBody)}
            className="rounded-lg border border-slate-600 bg-slate-800 px-4 py-2 text-sm text-slate-200 hover:bg-slate-700 transition-colors"
          >
            Copy Request
          </button>
        </div>
      </section>

      <section className="p-6 flex flex-col gap-4 overflow-y-auto bg-slate-900/30">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-300">Response</h2>
          {responseTime !== null && (
            <span className="text-xs text-slate-500">{responseTime} ms</span>
          )}
        </div>

        {error && (
          <p className="text-sm text-red-400 bg-red-950/40 border border-red-800 rounded-lg p-3">
            {error}
          </p>
        )}

        {response && (
          <>
            <div className="rounded-xl border border-slate-700 overflow-hidden">
              <SyntaxHighlighter
                language="json"
                style={vscDarkPlus}
                customStyle={{ margin: 0, fontSize: '12px', background: '#0d1117' }}
              >
                {JSON.stringify(response, null, 2)}
              </SyntaxHighlighter>
            </div>
            <button
              type="button"
              onClick={() => copyText(JSON.stringify(response, null, 2))}
              className="self-start rounded-lg border border-slate-600 bg-slate-800 px-4 py-2 text-sm text-slate-200 hover:bg-slate-700 transition-colors"
            >
              Copy Response
            </button>
          </>
        )}

        {!response && !error && (
          <p className="text-sm text-slate-500 text-center py-16">
            Send a request to see the raw JSON response here.
          </p>
        )}
      </section>
    </div>
  );
}
