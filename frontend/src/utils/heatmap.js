export function tokenizeWords(text) {
  if (!text) return [];
  return text.match(/\b[\w']+\b/gi) || [];
}

export function buildHeatmapTokens(sentence, sourceChunk) {
  if (!sentence) return [];

  const sourceWords = new Set(
    tokenizeWords(sourceChunk).map((w) => w.toLowerCase()),
  );

  const parts = sentence.split(/(\s+)/);
  return parts.map((part, index) => {
    const wordMatch = part.match(/^[\w']+$/);
    if (!wordMatch) {
      return { text: part, match: null, key: index };
    }
    const isMatch = sourceWords.has(part.toLowerCase());
    return { text: part, match: isMatch, key: index };
  });
}
