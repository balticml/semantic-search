/* Search by meaning over precomputed vectors: int8 unit vectors in base64 (value x scale), the
   catalogue's from artifacts/search/index.json and the site's passages from the Ask index, both
   made with the same int8 model the browser runs. */

/**
 * @typedef {{ dim: number, scale: number, vectors: string }} VectorsJson
 * @typedef {{ dim: number, scale: number, n: number, rows: Int8Array }} Vectors
 */

/**
 * @param {VectorsJson} json
 * @param {number} n rows expected (products or passages)
 * @returns {Vectors}
 */
export function decodeVectors(json, n) {
  const bytes = Uint8Array.from(atob(json.vectors), (c) => c.charCodeAt(0));
  const rows = new Int8Array(bytes.buffer);
  if (rows.length !== n * json.dim) throw new Error(`expected ${n} vectors of ${json.dim}, got ${rows.length} values`);
  return { dim: json.dim, scale: json.scale, n, rows };
}

/**
 * Rows closest to `query` (a unit vector), best first; ties by row.
 * @param {Float32Array | number[]} query
 * @param {Vectors} vectors
 * @param {number} k
 * @returns {{ row: number, score: number }[]}
 */
export function nearest(query, vectors, k) {
  const { dim, scale, n, rows } = vectors;
  const scores = new Float32Array(n);
  for (let r = 0; r < n; r++) {
    let s = 0;
    const off = r * dim;
    for (let d = 0; d < dim; d++) s += query[d] * rows[off + d];
    scores[r] = s * scale;
  }
  return Array.from(scores.keys())
    .sort((a, b) => scores[b] - scores[a] || a - b)
    .slice(0, k)
    .map((row) => ({ row, score: scores[row] }));
}
