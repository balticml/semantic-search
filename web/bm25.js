/* Keyword search: BM25 over product names, the same code as src/semantic_search/bm25.py
   (tests/bm25_cases.json keeps the two equal). */

const WORD = /[\p{L}\p{N}]+/gu;

/**
 * English plurals folded: "cakes" → "cake", "boxes" → "box", "berries" → "berry".
 * @param {string} word
 */
export function stem(word) {
  if (word.length > 4 && word.endsWith("ies")) return `${word.slice(0, -3)}y`;
  if (word.length > 4 && ["ches", "shes", "sses", "xes"].some((s) => word.endsWith(s))) return word.slice(0, -2);
  if (word.length > 3 && word.endsWith("s") && !["ss", "us", "is"].some((s) => word.endsWith(s))) {
    return word.slice(0, -1);
  }
  return word;
}

/**
 * `text` cut into words and what lies between them, each word marked when its term is in
 * `query`: what the keyword search matched, for highlighting.
 * @param {string} text
 * @param {string} query
 * @returns {{ text: string, hit: boolean }[]}
 */
export function matched(text, query) {
  const wanted = new Set(terms(query));
  /** @type {{ text: string, hit: boolean }[]} */
  const out = [];
  let at = 0;
  for (const m of text.matchAll(WORD)) {
    if (m.index > at) out.push({ text: text.slice(at, m.index), hit: false });
    out.push({ text: m[0], hit: wanted.has(stem(m[0].toLowerCase())) });
    at = m.index + m[0].length;
  }
  if (at < text.length) out.push({ text: text.slice(at), hit: false });
  return out;
}

/** @param {string} text */
export function terms(text) {
  return (text.toLowerCase().match(WORD) ?? []).map(stem);
}

export class BM25 {
  /**
   * @param {string[]} docs
   * @param {number} [k1]
   * @param {number} [b]
   */
  constructor(docs, k1 = 1.2, b = 0.75) {
    this.k1 = k1;
    this.b = b;
    /** @type {Map<string, number>[]} */
    this.docs = docs.map((d) => {
      const counts = new Map();
      for (const t of terms(d)) counts.set(t, (counts.get(t) ?? 0) + 1);
      return counts;
    });
    this.lengths = this.docs.map((c) => [...c.values()].reduce((s, n) => s + n, 0));
    this.avg = this.lengths.reduce((s, n) => s + n, 0) / docs.length;
    /** @type {Map<string, number>} */
    const df = new Map();
    for (const c of this.docs) for (const t of c.keys()) df.set(t, (df.get(t) ?? 0) + 1);
    const n = docs.length;
    /** @type {Map<string, number>} */
    this.idf = new Map([...df].map(([t, f]) => [t, Math.log(1 + (n - f + 0.5) / (f + 0.5))]));
  }

  /** @param {string} query */
  scores(query) {
    const q = [...new Set(terms(query))].filter((t) => this.idf.has(t));
    return this.docs.map((c, i) => {
      const norm = this.k1 * (1 - this.b + (this.b * this.lengths[i]) / this.avg);
      let s = 0;
      for (const t of q) {
        const f = c.get(t);
        if (f) s += ((this.idf.get(t) ?? 0) * f * (this.k1 + 1)) / (f + norm);
      }
      return s;
    });
  }

  /**
   * The best `k` documents with a score above zero, best first; ties by index.
   * @param {string} query
   * @param {number} [k]
   */
  search(query, k = 10) {
    const s = this.scores(query);
    return s
      .map((_, i) => i)
      .filter((i) => s[i] > 0)
      .sort((a, b) => s[b] - s[a] || a - b)
      .slice(0, k);
  }
}
