/* The "Ask about Baltic ML" box: a question in any of the site's languages, answered with up to
   three passages of the site, verbatim, each linking to where it stands. Below the threshold it
   says it is not sure. Uses the search widget's model, loaded once per page.

   import { createAskWidget } from "./ask-widget.js";
   createAskWidget(document.querySelector("#ask"), { askUrl: "/assets/ask/en.json" });

   The box can be written in the page (see ASK_MARKUP): its words are then the page's own, which
   the site translates with the rest of the page. An empty root gets the English markup. */

import { answer, loadAsk } from "./ask.js";
import { DEFAULTS, readUrlOptions } from "./config.js";
import { loadEncoder } from "./model.js";

export const ASK_DEFAULTS = {
  askUrl: "/assets/ask/en.json",
  /** best score below which the box says it is not sure (search-ask on the dev questions) */
  threshold: 0.38,
  /** a passage this far below the best is not shown: on the written questions the right second
   * passage scores within a few hundredths of the first, a stray one further down */
  margin: 0.08,
  k: 3,
};

/** The box in English: a form, example questions, the answer area and the three messages. */
export const ASK_MARKUP = `<form class="ask-form"><input class="ask-input" type="text" maxlength="200" \
placeholder="Ask about this site" aria-label="Ask about this site"><button class="ask-go" type="submit">Ask</button></form>
<div class="ask-examples"><button class="ask-chip" type="button">Who is behind this site?</button>\
<button class="ask-chip" type="button">How are invoices read?</button>\
<button class="ask-chip" type="button">Where does my data go?</button></div>
<div class="ask-out" aria-live="polite"></div>
<p class="ask-reading" hidden>Reading the site, once: a 49 MB model your browser keeps.</p>
<p class="ask-unsure" hidden>I'm not sure. Write to hello@balticml.eu.</p>
<p class="ask-failed" hidden>The box could not load in this browser. Write to hello@balticml.eu.</p>`;

/**
 * @template {Element} E
 * @param {ParentNode} root
 * @param {string} selector
 * @returns {E}
 */
function find(root, selector) {
  const node = root.querySelector(selector);
  if (!node) throw new Error(`the Ask box needs ${selector}`);
  return /** @type {E} */ (node);
}

/**
 * @param {HTMLElement} root
 * @param {Partial<typeof DEFAULTS & typeof ASK_DEFAULTS>} [options]
 */
export function createAskWidget(root, options = {}) {
  const urlOpts = options.urlOptions === false ? {} : readUrlOptions(globalThis.location?.search ?? "");
  const opts = { ...DEFAULTS, ...ASK_DEFAULTS, ...options, ...urlOpts };
  if (!root.querySelector(".ask-form")) root.innerHTML = ASK_MARKUP;

  const form = /** @type {HTMLFormElement} */ (find(root, ".ask-form"));
  const input = /** @type {HTMLInputElement} */ (find(root, ".ask-input"));
  const out = /** @type {HTMLElement} */ (find(root, ".ask-out"));
  /** @param {string} name */
  const message = (name) => {
    const p = /** @type {HTMLElement} */ (find(root, `.ask-${name}`).cloneNode(true));
    p.hidden = false;
    return p;
  };

  /** @type {Promise<import("./ask.js").AskIndex> | null} */
  let index = null;
  let run = 0;

  async function ask() {
    const q = input.value.trim();
    if (!q) return;
    const id = ++run;
    out.replaceChildren(message("reading"));
    index ??= loadAsk(opts.askUrl);
    let vec;
    let ix;
    try {
      const enc = await loadEncoder(opts);
      ix = await index;
      [vec] = await enc.embed([q], true);
    } catch {
      index = null; // the next question tries again
      if (id === run) out.replaceChildren(message("failed"));
      return;
    }
    if (id !== run) return;
    const hits = answer(vec, ix, opts);
    if (!hits.length) {
      out.replaceChildren(message("unsure"));
      return;
    }
    out.replaceChildren(
      ...hits.map(({ passage }) => {
        const item = document.createElement("blockquote");
        item.className = "ask-passage";
        const text = document.createElement("p");
        text.className = "ask-text";
        text.textContent = passage.text;
        const link = document.createElement("a");
        link.className = "ask-source";
        link.textContent = passage.title;
        link.href = passage.url;
        item.append(text, link);
        return item;
      }),
    );
  }

  for (const chip of Array.from(root.querySelectorAll(".ask-chip"))) {
    chip.addEventListener("click", () => {
      input.value = chip.textContent ?? "";
      ask();
    });
  }
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    ask();
  });
  input.addEventListener("focus", () => loadEncoder(opts).catch(() => {}), { once: true });
  root.classList.add("ask-ready");
  return { ask };
}
