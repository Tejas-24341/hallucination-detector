import jsPDF from 'jspdf';
import autoTable from 'jspdf-autotable';

function formatNliConfidence(confidence) {
  const percentage = (confidence ?? 0) * 100;
  return percentage >= 99.95 ? '>99.9%' : `${percentage.toFixed(1)}%`;
}

function buildCorrectedParagraph(results, correctedOutput) {
  if (correctedOutput != null) return correctedOutput;
  return results
    .filter((r) => !['removed_not_in_source', 'error'].includes(r.correction_status))
    .map((r) => {
      if (r.correction_status === 'corrected') return r.corrected_text;
      if (r.correction_status === 'not_needed' || r.original_verdict === 'GROUNDED') return r.text;
      return '';
    })
    .filter(Boolean)
    .join(' ');
}

export default function ExportReport({
  results,
  trustScore,
  counts,
  sourceText,
  llmOutput,
  correctedOutput,
}) {
  const exportJson = () => {
    const payload = {
      exported_at: new Date().toISOString(),
      overall_trust_score: trustScore,
      counts,
      source_text: sourceText,
      llm_output: llmOutput,
      corrected_output: buildCorrectedParagraph(results, correctedOutput),
      sentences: results,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `hallucination-report-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const exportPdf = () => {
    const doc = new jsPDF();
    const now = new Date();
    const corrected = buildCorrectedParagraph(results, correctedOutput);
    const pct = Math.round((trustScore ?? 0) * 100);

    doc.setFontSize(20);
    doc.text('Hallucination Detection Report', 14, 20);

    doc.setFontSize(10);
    doc.setTextColor(100);
    doc.text(now.toLocaleString(), 14, 28);

    doc.setFontSize(36);
    doc.setTextColor(34, 197, 94);
    doc.text(`${pct}%`, 14, 48);
    doc.setFontSize(12);
    doc.setTextColor(60);
    doc.text('Overall Trust Score', 14, 56);

    autoTable(doc, {
      startY: 64,
      head: [['Metric', 'Count']],
      body: [
        ['Total Sentences', String(counts.total)],
        ['Grounded', String(counts.grounded_count)],
        ['Hallucinated', String(counts.hallucinated_count)],
        ['Unsupported', String(counts.unsupported_count)],
      ],
      theme: 'grid',
      headStyles: { fillColor: [30, 41, 59] },
    });

    const sentenceRows = results.map((r) => [
      r.verdict,
      formatNliConfidence(r.confidence),
      `${Math.round((r.risk_score ?? 0) * 100)}%`,
      r.text?.slice(0, 120) || '',
    ]);

    autoTable(doc, {
      startY: doc.lastAutoTable.finalY + 10,
      head: [['Verdict', 'NLI confidence', 'Risk', 'Sentence']],
      body: sentenceRows,
      theme: 'striped',
      headStyles: { fillColor: [30, 41, 59] },
      styles: { fontSize: 8, cellWidth: 'wrap' },
      columnStyles: { 3: { cellWidth: 90 } },
    });

    let y = doc.lastAutoTable.finalY + 12;
    doc.setFontSize(12);
    doc.setTextColor(30);
    doc.text('Corrected Output', 14, y);
    y += 6;
    doc.setFontSize(9);
    doc.setTextColor(60);
    const correctedLines = doc.splitTextToSize(corrected, 180);
    doc.text(correctedLines, 14, y);

    doc.save(`hallucination-report-${Date.now()}.pdf`);
  };

  if (!results.length) return null;

  return (
    <div className="flex gap-2">
      <button
        type="button"
        onClick={exportPdf}
        className="rounded-lg border border-slate-600 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition-colors"
      >
        Export PDF Report
      </button>
      <button
        type="button"
        onClick={exportJson}
        className="rounded-lg border border-slate-600 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition-colors"
      >
        Export JSON
      </button>
    </div>
  );
}
