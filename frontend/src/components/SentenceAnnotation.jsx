import { useState } from 'react';

import DiffView from './DiffView';

import { buildHeatmapTokens } from '../utils/heatmap';

import { saveFeedbackEntry } from '../utils/storage';



const VERDICT_STYLES = {

  GROUNDED: {

    border: 'border-green-600/50',

    bg: 'bg-green-950/40',

    badge: 'bg-green-700 text-green-100',

    dot: 'bg-green-500',

  },

  HALLUCINATED: {

    border: 'border-red-600/50',

    bg: 'bg-red-950/40',

    badge: 'bg-red-700 text-red-100',

    dot: 'bg-red-500',

  },

  UNSUPPORTED: {

    border: 'border-yellow-600/50',

    bg: 'bg-yellow-950/30',

    badge: 'bg-yellow-700 text-yellow-100',

    dot: 'bg-yellow-500',

  },

};



function formatNliConfidence(confidence) {

  const pct = (confidence ?? 0) * 100;

  if (pct >= 99.95) return '>99.9%';

  return `${pct.toFixed(1)}%`;

}



function NliProbBars({ probs }) {

  if (!probs) return null;

  const rows = [

    { key: 'entailment', label: 'E', color: 'bg-green-600' },

    { key: 'neutral', label: 'N', color: 'bg-yellow-600' },

    { key: 'contradiction', label: 'C', color: 'bg-red-600' },

  ];

  return (

    <div className="flex gap-2 items-end h-8">

      {rows.map(({ key, label, color }) => (

        <div key={key} className="flex flex-col items-center gap-0.5 flex-1">

          <div className="w-full h-6 bg-slate-800 rounded overflow-hidden flex items-end">

            <div

              className={`w-full ${color} opacity-80`}

              style={{ height: `${(probs[key] ?? 0) * 100}%` }}

            />

          </div>

          <span className="text-[10px] text-slate-500">{label}</span>

        </div>

      ))}

    </div>

  );

}



function EvidenceBlock({

  evidence_relation,

  source_label,

  evidence_sentence,

  retrieval_similarity,

  source_chunk,

}) {

  const [showFull, setShowFull] = useState(false);

  const label = source_label || 'source';

  const sim = retrieval_similarity != null ? retrieval_similarity.toFixed(2) : '0.00';

  const highlight = (

    <span className="bg-indigo-900/50 text-indigo-100 rounded px-0.5">{evidence_sentence}</span>

  );



  let lead = null;

  if (evidence_relation === 'supports') {

    lead = (

      <>

        Supported by {label}: {highlight}

      </>

    );

  } else if (evidence_relation === 'contradicts') {

    lead = (

      <>

        Contradicted by {label}: {highlight}

      </>

    );

  } else {

    lead = (

      <>

        Not mentioned in the source. Closest passage ({label}, relevance {sim}): {highlight}

      </>

    );

  }



  return (

    <div className="text-xs text-slate-300">

      <p className="leading-relaxed">{lead}</p>

      {source_chunk && (

        <button

          type="button"

          onClick={() => setShowFull(!showFull)}

          className="mt-1 text-indigo-400 hover:text-indigo-300"

        >

          {showFull ? 'Hide full passage' : 'Show full passage'}

        </button>

      )}

      {showFull && source_chunk && (

        <p className="mt-2 text-slate-400 bg-slate-900/80 rounded p-2 max-h-32 overflow-y-auto">

          {source_chunk}

        </p>

      )}

    </div>

  );

}



function HeatmapText({ sentence, sourceChunk }) {

  const tokens = buildHeatmapTokens(sentence, sourceChunk);

  return (

    <p className="text-sm text-slate-100 leading-relaxed">

      {tokens.map((token) => {

        if (token.match === null) {

          return <span key={token.key}>{token.text}</span>;

        }

        return (

          <span

            key={token.key}

            className={

              token.match

                ? 'bg-green-600/40 text-green-100 rounded-sm px-0.5'

                : 'bg-red-600/40 text-red-100 rounded-sm px-0.5'

            }

          >

            {token.text}

          </span>

        );

      })}

    </p>

  );

}



export default function SentenceAnnotation({

  text,

  verdict,

  original_verdict,

  confidence,

  nli_probs,

  risk_score,

  source_chunk,

  source_label,

  evidence_relation,

  evidence_sentence,

  retrieval_similarity,

  rewritten,

  corrected_text,

  correction_status,

  correction_error,

  onFeedback,

}) {

  const [expanded, setExpanded] = useState(false);

  const [feedbackGiven, setFeedbackGiven] = useState(null);

  const [showToast, setShowToast] = useState(false);



  const activeVerdict = verdict;

  const style = VERDICT_STYLES[activeVerdict] || VERDICT_STYLES.UNSUPPORTED;

  const riskPct = Math.round((risk_score ?? 0) * 100);

  const showHeatmap = activeVerdict === 'HALLUCINATED' && source_chunk;

  const showRewriteBadge =

    original_verdict &&

    verdict &&

    original_verdict !== verdict &&

    original_verdict === 'HALLUCINATED';



  const handleFeedback = (agrees) => {

    const entry = {

      sentence: text,

      verdict,

      user_agrees: agrees,

      timestamp: new Date().toISOString(),

    };

    saveFeedbackEntry(entry);

    setFeedbackGiven(agrees ? 'up' : 'down');

    setShowToast(true);

    onFeedback?.();

    setTimeout(() => setShowToast(false), 2000);

  };



  const diffRewritten =
    correction_status === 'corrected' && corrected_text && corrected_text !== text
      ? corrected_text
      : null;



  return (

    <div

      className={`rounded-xl border ${style.border} ${style.bg} overflow-hidden transition-all animate-fade-in relative`}

    >

      {showToast && (

        <div className="absolute top-2 right-2 z-10 rounded-lg bg-slate-800 border border-slate-600 px-2 py-1 text-xs text-green-400 shadow-lg">

          Feedback saved

        </div>

      )}



      {correction_status === 'error' && correction_error && (

        <div className="mx-3 mt-3 text-xs text-red-200 bg-red-950/50 border border-red-700 rounded p-2">

          Correction error: {correction_error}

        </div>

      )}



      <button

        type="button"

        onClick={() => setExpanded(!expanded)}

        className="w-full text-left p-3 flex items-start gap-3 hover:bg-white/5 transition-colors"

      >

        <span className={`mt-1.5 h-2.5 w-2.5 rounded-full shrink-0 ${style.dot}`} />

        <div className="flex-1 min-w-0">

          {showHeatmap ? (

            <HeatmapText sentence={text} sourceChunk={source_chunk} />

          ) : (

            <p className="text-sm text-slate-100 leading-relaxed">{text}</p>

          )}

          <div className="mt-2 flex flex-wrap items-center gap-2">

            <span className={`text-xs font-semibold px-2 py-0.5 rounded ${style.badge}`}>

              {activeVerdict}

            </span>

            {showRewriteBadge && (

              <span className="text-xs font-medium px-2 py-0.5 rounded bg-indigo-900/60 text-indigo-200 border border-indigo-700/50">

                Detected as HALLUCINATED, fixed by rewrite

              </span>

            )}

            <span

              className="text-xs text-slate-400"

              title="How sure the NLI model is about its label. This is not proof the label is correct; NLI models are often over-confident."

            >

              NLI confidence: {formatNliConfidence(confidence)}

            </span>

          </div>

          {evidence_sentence && (

            <div className="mt-2">

              <EvidenceBlock

                evidence_relation={evidence_relation}

                source_label={source_label}

                evidence_sentence={evidence_sentence}

                retrieval_similarity={retrieval_similarity}

                source_chunk={source_chunk}

              />

            </div>

          )}

        </div>

        <span className="text-slate-500 text-xs shrink-0">{expanded ? '▲' : '▼'}</span>

      </button>



      <div className="px-3 pb-2 flex items-center gap-2">

        <button

          type="button"

          onClick={() => handleFeedback(true)}

          disabled={feedbackGiven !== null}

          className={`rounded-lg px-2 py-1 text-sm transition-colors ${

            feedbackGiven === 'up'

              ? 'bg-green-800/60 text-green-200'

              : 'bg-slate-800 text-slate-400 hover:bg-slate-700'

          }`}

          title="Agree with verdict"

        >

          👍

        </button>

        <button

          type="button"

          onClick={() => handleFeedback(false)}

          disabled={feedbackGiven !== null}

          className={`rounded-lg px-2 py-1 text-sm transition-colors ${

            feedbackGiven === 'down'

              ? 'bg-red-800/60 text-red-200'

              : 'bg-slate-800 text-slate-400 hover:bg-slate-700'

          }`}

          title="Disagree with verdict"

        >

          👎

        </button>

      </div>



      {expanded && (

        <div className="px-3 pb-3 pt-0 border-t border-slate-700/50 space-y-3">

          <div>

            <p className="text-xs text-slate-400 mb-1">NLI class probabilities</p>

            <NliProbBars probs={nli_probs} />

          </div>

          <div>

            <p className="text-xs text-slate-400 mb-1">Risk score</p>

            <div className="h-2 rounded-full bg-slate-800 overflow-hidden">

              <div

                className={`h-full rounded-full transition-all ${

                  riskPct > 60 ? 'bg-red-500' : riskPct > 30 ? 'bg-yellow-500' : 'bg-green-500'

                }`}

                style={{ width: `${riskPct}%` }}

              />

            </div>

            <p className="text-xs text-slate-500 mt-0.5">{riskPct}% risk</p>

          </div>



          {(correction_status === 'removed_not_in_source' || correction_status === 'error') ? (
            <DiffView
              original={text}
              status={correction_status}
              correctionError={correction_error}
            />
          ) : diffRewritten ? (
            <DiffView original={text} rewritten={diffRewritten} status={correction_status} />
          ) : (
            null
          )}

        </div>

      )}

    </div>

  );

}
