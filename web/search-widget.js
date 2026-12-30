/* The search widget: one box, two result lists side by side, keyword search and search by meaning.

   import { createSearchWidget } from "./search-widget.js";
   createSearchWidget(document.querySelector("#demo"));

   Keyword search (BM25 over product names) runs at once; search by meaning embeds the query with
   a small multilingual model in the browser and compares it with the catalogue's vectors, made
   ahead of time. Nothing typed here leaves the page. */

import { BM25, matched } from "./bm25.js";
import { DEFAULTS, readUrlOptions } from "./config.js";
import { loadEncoder } from "./model.js";
import { decodeVectors, nearest } from "./search.js";
import { COLOURS, formatPrice, swatchColours, typeWord } from "./tiles.js";

/** @typedef {{ id: string, name: string, price: number }} Product */

/**
 * @template {keyof HTMLElementTagNameMap} K
 * @param {K} tag
 * @param {string} [className]
 * @param {string} [text]
 * @returns {HTMLElementTagNameMap[K]}
 */
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/**
 * A thin bar of the colours a name mentions, the swatches of the shop's product tiles in a list;
 * a plain one when the name has no colour, with the product type as a tooltip.
 * @param {string} name
 */
function colourBar(name) {
  const bar = el("span", "ss-bar");
  bar.setAttribute("aria-hidden", "true");
  for (const c of swatchColours(name)) {
    const stripe = el("span", c === "white" ? "ss-stripe ss-stripe-white" : "ss-stripe");
    stripe.style.background = COLOURS[c];
    bar.append(stripe);
  }
  if (!bar.childElementCount) bar.title = typeWord(name);
  return bar;
}

/**
 * @param {Product} p
 * @param {string} [query] keyword search: the matched words are marked
 */
function row(p, query) {
  const li = el("li", "ss-item");
  const name = el("span", "ss-item-name");
  if (query) {
    for (const part of matched(p.name, query)) name.append(part.hit ? el("b", "ss-hit", part.text) : part.text);
  } else {
    name.textContent = p.name;
  }
  const text = el("span", "ss-item-text");
  text.append(name, el("span", "ss-item-price", formatPrice(p.price)));
  li.append(colourBar(p.name), text);
  return li;
}

/**
 * @param {string} title
 * @param {string} how
 */
function column(title, how) {
  const box = el("section", "ss-col");
  const head = el("div", "ss-col-head");
  head.append(el("h3", "ss-col-title", title), el("p", "ss-col-how", how));
  const list = el("ol", "ss-list");
  const note = el("p", "ss-col-note");
  box.append(head, note, list);
  return { box, list, note };
}

/**
 * @param {HTMLElement} root
 * @param {Partial<import("./config.js").SearchOptions>} [options]
 */
export function createSearchWidget(root, options = {}) {
  const urlOpts = options.urlOptions === false ? {} : readUrlOptions(globalThis.location?.search ?? "");
  const opts = { ...DEFAULTS, ...options, ...urlOpts };

  const form = el("form", "ss-form");
  form.setAttribute("role", "search");
  const input = el("input", "ss-input");
  input.type = "search";
  input.placeholder = "What are you looking for?";
  input.setAttribute("aria-label", "Search the shop");
  input.maxLength = 120;
  const go = el("button", "ss-go", "Search");
  go.type = "submit";
  form.append(input, go);

  const examples = el("div", "ss-examples");
  examples.append(el("span", "ss-eyebrow", "Try"));
  for (const ex of opts.examples) {
    const chip = el("button", "ss-chip", ex.text);
    chip.type = "button";
    chip.lang = { Polski: "pl", Deutsch: "de" }[ex.language] ?? "en";
    chip.addEventListener("click", () => {
      input.value = ex.text;
      search();
    });
    examples.append(chip);
  }

  const status = el("p", "ss-status");
  status.setAttribute("aria-live", "polite");
  const keyword = column("Keyword search", "Product names that contain your words");
  const meaning = column("Search by meaning", "A small model in your browser");
  const results = el("div", "ss-results");
  results.hidden = true;
  results.append(keyword.box, meaning.box);

  const debugBox = el("pre", "ss-debug");
  debugBox.hidden = !opts.debug;
  const t0 = performance.now();
  /** @param {string} line */
  const log = (line) => {
    if (opts.debug) debugBox.textContent += `${((performance.now() - t0) / 1000).toFixed(1)}s ${line}\n`;
  };

  root.replaceChildren(form, examples, status, results, debugBox);

  /** @type {Promise<{ catalogue: Product[], bm25: BM25, vectors: import("./search.js").Vectors }> | null} */
  let data = null;
  /** @type {Promise<import("./model.js").Encoder> | null} */
  let encoder = null;
  let ready = false;
  let run = 0;
  let timer = 0;

  /** @param {string} url */
  async function getJson(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    return r.json();
  }

  function loadData() {
    data ??= Promise.all([getJson(opts.catalogueUrl), getJson(opts.indexUrl)]).then(([catalogue, index]) => {
      log(`catalogue ${catalogue.length} products`);
      return {
        catalogue,
        bm25: new BM25(catalogue.map((/** @type {Product} */ p) => p.name)),
        vectors: decodeVectors(index, catalogue.length),
      };
    });
    data.catch((err) => {
      log(`catalogue failed: ${err.message}`);
      data = null; // the next search tries again
    });
    return data;
  }

  function loadModel() {
    if (encoder) return encoder;
    meaning.note.textContent = ""; // a new load: what the last one left (it failed) goes
    /** @type {Record<string, { loaded: number, total: number }>} */
    const files = {};
    encoder = loadEncoder(
      opts,
      (p) => {
        if (p.status !== "progress" || !p.file || !p.total) return;
        files[p.file] = { loaded: p.loaded ?? 0, total: p.total };
        const all = Object.values(files);
        const done = all.reduce((s, f) => s + f.loaded, 0);
        const total = all.reduce((s, f) => s + f.total, 0);
        if (!results.hidden) {
          meaning.note.textContent = `Loading the model, once: ${Math.round(done / 1e6)} of ${Math.round(total / 1e6)} MB`;
        }
      },
      log,
    );
    encoder.then(
      () => (ready = true),
      (err) => {
        log(`model failed: ${err.message}`);
        encoder = null; // the next search tries again
      },
    );
    return encoder;
  }

  /**
   * @param {{ list: HTMLOListElement, note: HTMLParagraphElement }} col
   * @param {Product[]} products
   * @param {string} empty
   * @param {string} [query]
   */
  function fill(col, products, empty, query = "") {
    col.list.replaceChildren(...products.map((p) => row(p, query)));
    col.note.textContent = products.length ? "" : empty;
  }

  async function search() {
    const query = input.value.trim();
    if (!query) return;
    const id = ++run;
    results.hidden = false;
    const model = loadModel();
    let shop;
    try {
      shop = await loadData();
    } catch {
      if (id === run) status.textContent = "The catalogue could not be loaded. Please try again.";
      return;
    }
    if (id !== run) return;
    const { catalogue, bm25, vectors } = shop;
    fill(
      keyword,
      bm25.search(query, opts.k).map((i) => catalogue[i]),
      "No product name contains these words.",
      query,
    );
    if (!ready) {
      meaning.list.replaceChildren();
      meaning.note.textContent ||= "Loading the model, once…";
    }
    let enc;
    try {
      enc = await model;
    } catch {
      if (id === run)
        meaning.note.textContent = "The model could not load in this browser. Keyword search still works.";
      return;
    }
    if (id !== run) return;
    const start = performance.now();
    let hits;
    try {
      const [vec] = await enc.embed([query], true);
      hits = nearest(vec, vectors, opts.k);
    } catch (err) {
      log(`search failed: ${/** @type {Error} */ (err).message}`);
      if (id === run) meaning.note.textContent = "Search by meaning failed for this text.";
      return;
    }
    const ms = Math.round(performance.now() - start);
    if (id !== run) return;
    fill(
      meaning,
      hits.map((h) => catalogue[h.row]),
      "",
    );
    status.textContent = `Searched ${catalogue.length.toLocaleString("en-GB")} products by meaning in ${ms} ms, in your browser.`;
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    search();
  });
  input.addEventListener("input", () => {
    if (results.hidden) return;
    globalThis.clearTimeout(timer);
    timer = globalThis.setTimeout(search, opts.debounceMs);
  });
  input.addEventListener(
    "focus",
    () => {
      loadData();
      loadModel();
    },
    { once: true },
  );

  return { search, loadModel };
}
