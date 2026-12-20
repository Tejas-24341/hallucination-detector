const FEEDBACK_KEY = 'hallucination_feedback';
const HISTORY_KEY = 'hallucination_history';
const MAX_HISTORY = 20;

export function loadFeedback() {
  try {
    return JSON.parse(localStorage.getItem(FEEDBACK_KEY) || '[]');
  } catch {
    return [];
  }
}

export function saveFeedbackEntry(entry) {
  const existing = loadFeedback();
  existing.push(entry);
  localStorage.setItem(FEEDBACK_KEY, JSON.stringify(existing));
}

export function exportFeedbackJson() {
  const data = loadFeedback();
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `hallucination-feedback-${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

export function loadHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]');
  } catch {
    return [];
  }
}

export function saveHistoryEntry(entry) {
  const existing = loadHistory();
  const next = [entry, ...existing].slice(0, MAX_HISTORY);
  localStorage.setItem(HISTORY_KEY, JSON.stringify(next));
  return next;
}

export function clearHistory() {
  localStorage.removeItem(HISTORY_KEY);
  return [];
}
