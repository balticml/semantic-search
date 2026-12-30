import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { BM25, matched, stem, terms } from "./bm25.js";

const cases = JSON.parse(readFileSync(new URL("../tests/bm25_cases.json", import.meta.url), "utf8"));
const catalogue = JSON.parse(readFileSync(new URL("../data/catalogue.json", import.meta.url), "utf8"));

test("plurals fold as in Python", () => {
  for (const [word, want] of Object.entries(cases.stem)) assert.equal(stem(word), want, word);
});

test("names split into the same terms as in Python", () => {
  for (const [text, want] of Object.entries(cases.terms)) assert.deepEqual(terms(text), want, text);
});

test("every test query ranks the catalogue as in Python", () => {
  const bm25 = new BM25(catalogue.map((/** @type {{ name: string }} */ p) => p.name));
  for (const [query, want] of Object.entries(cases.search)) assert.deepEqual(bm25.search(query, 10), want, query);
});

test("matched marks the words of a name whose term the query has, plurals folded", () => {
  assert.deepEqual(matched("Set Of 3 Cake Tins", "cakes tin"), [
    { text: "Set", hit: false },
    { text: " ", hit: false },
    { text: "Of", hit: false },
    { text: " ", hit: false },
    { text: "3", hit: false },
    { text: " ", hit: false },
    { text: "Cake", hit: true },
    { text: " ", hit: false },
    { text: "Tins", hit: true },
  ]);
});
