import assert from "node:assert/strict";
import { test } from "node:test";

import { answer, decodeAsk, loadAsk } from "./ask.js";
import { readUrlOptions } from "./config.js";
import { padBatch } from "./model.js";
import { decodeVectors, nearest } from "./search.js";
import { formatPrice, swatchColours, typeWord } from "./tiles.js";

/** @param {number[][]} rows */
const b64 = (rows) => Buffer.from(Int8Array.from(rows.flat()).buffer).toString("base64");

test("vectors decode to their int8 rows and refuse a count that does not match", () => {
  const vectors = decodeVectors(
    {
      dim: 2,
      scale: 1 / 127,
      vectors: b64([
        [127, 0],
        [0, -127],
      ]),
    },
    2,
  );
  assert.deepEqual([...vectors.rows], [127, 0, 0, -127]);
  assert.throws(() => decodeVectors({ dim: 2, scale: 1 / 127, vectors: b64([[1, 2]]) }, 2));
});

test("nearest ranks by dot product times the stored scale, ties by row", () => {
  const vectors = decodeVectors(
    {
      dim: 2,
      scale: 1 / 127,
      vectors: b64([
        [0, 127],
        [127, 0],
        [127, 0],
      ]),
    },
    3,
  );
  const hits = nearest([1, 0], vectors, 2);
  assert.deepEqual(
    hits.map((h) => h.row),
    [1, 2],
  );
  assert.equal(hits[0].score, 1);
});

test("the Ask box answers above the threshold and drops passages far below the best", () => {
  const ask = decodeAsk({
    dim: 2,
    scale: 1 / 127,
    passages: ["NDA", "GDPR", "Price"].map((title) => ({ title, text: title, url: "/" })),
    vectors: b64([
      [127, 0],
      [120, 40],
      [0, 127],
    ]),
  });
  const opts = { k: 3, threshold: 0.5, margin: 0.1 };
  assert.deepEqual(
    answer([1, 0], ask, opts).map((h) => h.passage.title),
    ["NDA", "GDPR"],
  );
  assert.deepEqual(answer([-1, 0], ask, opts), []);
});

test("the Ask index loads, and a failed download rejects only where it is awaited", async () => {
  const json = { dim: 1, scale: 1 / 127, passages: [{ title: "NDA", text: "Yes.", url: "/" }], vectors: b64([[127]]) };
  /** @param {object} response */
  const get = (response) => /** @type {typeof fetch} */ (async () => response);
  const ask = await loadAsk("/ask.json", get({ ok: true, json: async () => json }));
  assert.equal(ask.passages[0].title, "NDA");
  assert.equal(ask.vectors.n, 1);

  let unhandled = 0;
  const count = () => unhandled++;
  process.on("unhandledRejection", count);
  const failed = loadAsk("/ask.json", get({ ok: false, status: 404 }));
  await new Promise((resolve) => setTimeout(resolve, 20));
  process.off("unhandledRejection", count);
  assert.equal(unhandled, 0);
  await assert.rejects(failed, /\/ask\.json: HTTP 404/);
});

test("padding fills with the pad id and masks it out", () => {
  const { ids, mask, width } = padBatch(
    [
      [0, 5, 2],
      [0, 2],
    ],
    1,
  );
  assert.equal(width, 3);
  assert.deepEqual([...ids], [0n, 5n, 2n, 0n, 2n, 1n]);
  assert.deepEqual([...mask], [1n, 1n, 1n, 1n, 1n, 0n]);
});

test("tiles: colours, product type and price as in the shop", () => {
  assert.deepEqual(swatchColours("Red White Cream Spotty Bunting"), ["red", "white", "ivory"]);
  assert.equal(typeWord("Regency Cakestand 3 Tier"), "Cakestand");
  assert.equal(formatPrice(1234.5), "£1,234.50");
});

test("URL switches: only a path for local models, threads within range", () => {
  assert.deepEqual(readUrlOptions("?debug&local=/artifacts/&threads=4"), {
    debug: true,
    localModelPath: "/artifacts/",
    threads: 4,
  });
  assert.deepEqual(readUrlOptions("?local=https://evil.example/&threads=99"), {});
});
