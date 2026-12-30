/* The "Ask about Baltic ML" box without the page: the passages closest to a question, or none
   when even the best is below the threshold. It shows the site's own text and generates nothing. */

import { decodeVectors, nearest } from "./search.js";

/**
 * @typedef {{ title: string, text: string, url: string }} Passage
 * @typedef {import("./search.js").VectorsJson & { passages: Passage[] }} AskJson
 * @typedef {{ passages: Passage[], vectors: import("./search.js").Vectors }} AskIndex
 */

/**
 * @param {AskJson} json
 * @returns {AskIndex}
 */
export function decodeAsk(json) {
  return { passages: json.passages, vectors: decodeVectors(json, json.passages.length) };
}

/**
 * The passage index at `url`. A failed download rejects where the promise is awaited: the caller
 * may wait for the model first, and the browser must not report the rejection as unhandled.
 * @param {string} url
 * @param {typeof fetch} [get]
 * @returns {Promise<AskIndex>}
 */
export function loadAsk(url, get = fetch) {
  const index = get(url).then((r) => {
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    return r.json().then(decodeAsk);
  });
  index.catch(() => {});
  return index;
}

/**
 * The best `k` passages for a question vector, or [] when the best scores under `threshold`.
 * Passages more than `margin` below the best are left out, so a clear answer comes alone.
 * @param {Float32Array | number[]} vector
 * @param {AskIndex} ask
 * @param {{ k: number, threshold: number, margin: number }} opts
 * @returns {{ passage: Passage, score: number }[]}
 */
export function answer(vector, ask, { k, threshold, margin }) {
  const hits = nearest(vector, ask.vectors, k);
  if (!hits.length || hits[0].score < threshold) return [];
  return hits
    .filter((h) => h.score >= hits[0].score - margin)
    .map((h) => ({ passage: ask.passages[h.row], score: h.score }));
}
