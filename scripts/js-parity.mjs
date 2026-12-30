// The widget's own code (web/model.js, web/search.js) on every test query, in Node, compared with
// the top ten Python found with the same export (parity.json, written by search-export).
// Needs transformers.js for Node, installed in any directory outside the repo:
//
//   npm install --prefix <dir> @huggingface/transformers@4.3.1
//   node scripts/js-parity.mjs artifacts/multilingual-minilm-shop-search <dir>
import { readFileSync } from "node:fs";
import { basename, dirname, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [exportDir, prefix] = process.argv.slice(2);
if (!exportDir || !prefix) {
  console.error("usage: node scripts/js-parity.mjs <export directory> <npm prefix of transformers.js>");
  process.exit(2);
}
const read = (/** @type {string} */ path) => readFileSync(new URL(path, import.meta.url), "utf-8");
const { loadEncoder } = await import("../web/model.js");
const { decodeVectors, nearest } = await import("../web/search.js");
const { DEFAULTS } = await import("../web/config.js");
const transformersUrl = pathToFileURL(
  resolve(prefix, "node_modules/@huggingface/transformers/dist/transformers.node.mjs"),
).href;
const encoder = await loadEncoder({
  ...DEFAULTS,
  transformersUrl,
  localModelPath: `${dirname(resolve(exportDir))}/`,
  modelId: basename(resolve(exportDir)),
  device: "cpu",
});
const index = JSON.parse(readFileSync(resolve(exportDir, "index.json"), "utf-8"));
const vectors = decodeVectors(index, index.ids.length);
const expected = JSON.parse(readFileSync(resolve(exportDir, "parity.json"), "utf-8"));
const queries = read("../data/queries.jsonl")
  .trim()
  .split("\n")
  .map((l) => JSON.parse(l));
let same = 0;
let total = 0;
for (const [lang, ranked] of Object.entries(expected)) {
  for (const q of queries) {
    const [vec] = await encoder.embed([q[lang]], true);
    const got = nearest(vec, vectors, 10).map((h) => index.ids[h.row]);
    total++;
    if (JSON.stringify(got) === JSON.stringify(ranked[q.id])) same++;
    else console.log(`differs: ${lang} ${q[lang]}\n  js     ${got.join(" ")}\n  python ${ranked[q.id].join(" ")}`);
  }
}
console.log(`${same} of ${total} queries: the same top ten as Python`);
process.exitCode = same === total ? 0 : 1;
