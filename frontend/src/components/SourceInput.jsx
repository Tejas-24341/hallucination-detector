import { useRef, useState } from 'react';

const API_BASE = import.meta.env.VITE_API_URL || '/api';
const MAX_PDFS = 3;

function buildCombinedText(documents) {
  return documents
    .map((doc, i) => `--- Document ${i + 1}: ${doc.label} ---\n${doc.text}`)
    .join('\n\n');
}

export default function SourceInput({
  sourceText,
  setSourceText,
  sourceDocuments,
  setSourceDocuments,
  disabled,
}) {
  const fileRef = useRef(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState(null);

  const applyDocuments = (documents) => {
    setSourceDocuments(documents);
    setSourceText(buildCombinedText(documents));
  };

  const handlePdfUpload = async (e) => {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;

    const remaining = MAX_PDFS - sourceDocuments.length;
    if (remaining <= 0) {
      setUploadError(`Maximum ${MAX_PDFS} PDFs allowed.`);
      return;
    }

    const toUpload = files.slice(0, remaining);
    setUploading(true);
    setUploadError(null);

    try {
      const newDocs = [...sourceDocuments];

      for (const file of toUpload) {
        const formData = new FormData();
        formData.append('pdf_file', file);

        const response = await fetch(`${API_BASE}/extract-pdf`, {
          method: 'POST',
          body: formData,
        });

        if (!response.ok) {
          throw new Error(`Failed to extract ${file.name}: ${response.status}`);
        }

        const data = await response.json();
        newDocs.push({
          label: data.filename || file.name,
          text: data.text,
        });
      }

      applyDocuments(newDocs);
    } catch (err) {
      setUploadError(err.message || 'PDF upload failed');
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = '';
    }
  };

  const removeDocument = (index) => {
    const next = sourceDocuments.filter((_, i) => i !== index);
    if (next.length === 0) {
      setSourceDocuments([]);
      setSourceText('');
    } else {
      applyDocuments(next);
    }
  };

  return (
    <div className="flex flex-col gap-2 h-full">
      <div className="flex items-center justify-between">
        <label className="text-sm font-semibold text-slate-300">Source Document</label>
        <span className="text-xs text-slate-500">{sourceText.length} chars</span>
      </div>

      {sourceDocuments.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {sourceDocuments.map((doc, i) => (
            <span
              key={`${doc.label}-${i}`}
              className="inline-flex items-center gap-1.5 rounded-full bg-slate-800 border border-slate-600 px-3 py-1 text-xs text-slate-200"
            >
              Document {i + 1}: {doc.label}
              <button
                type="button"
                onClick={() => removeDocument(i)}
                disabled={disabled}
                className="text-slate-400 hover:text-red-400 transition-colors"
                aria-label={`Remove ${doc.label}`}
              >
                ×
              </button>
            </span>
          ))}
        </div>
      )}

      <textarea
        className="flex-1 min-h-[200px] w-full rounded-xl border border-slate-700 bg-slate-900 p-3 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 resize-none"
        placeholder="Paste your source document here..."
        value={sourceText}
        onChange={(e) => {
          setSourceText(e.target.value);
          if (!e.target.value.trim()) {
            setSourceDocuments([]);
          }
        }}
        disabled={disabled}
      />

      <div className="flex gap-2 items-center">
        <input
          ref={fileRef}
          type="file"
          accept="application/pdf"
          multiple
          className="hidden"
          onChange={handlePdfUpload}
          disabled={disabled || uploading || sourceDocuments.length >= MAX_PDFS}
        />
        <button
          type="button"
          onClick={() => fileRef.current?.click()}
          disabled={disabled || uploading || sourceDocuments.length >= MAX_PDFS}
          className="rounded-lg border border-slate-600 bg-slate-800 px-4 py-2 text-sm font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
        >
          {uploading ? 'Extracting...' : `Upload PDF (${sourceDocuments.length}/${MAX_PDFS})`}
        </button>
        {uploadError && <span className="text-xs text-red-400">{uploadError}</span>}
      </div>
    </div>
  );
}
