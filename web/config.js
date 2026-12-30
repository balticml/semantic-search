/* The widgets' options, the example searches and the support switches in the page URL. */

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.1/dist/transformers.min.js";
// The plain CPU build of the ONNX Runtime that transformers.js 4.3.1 bundles: WebKit 26 keeps
// compiling the bundled build after inference until iOS kills the tab (microsoft/onnxruntime#26827).
const ORT_WASM_URL =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/ort-wasm-simd-threaded";

/**
 * @typedef {{ text: string, language: string }} Example
 * @typedef {typeof DEFAULTS} SearchOptions
 */

export const DEFAULTS = {
  modelId: "balticml/multilingual-minilm-shop-search",
  revision: "v1.1.0", // a tag on the Hub: the browser cache is keyed by URL, so updates must change it
  transformersUrl: TRANSFORMERS_URL,
  ortWasmUrl: ORT_WASM_URL, // without the extension: .mjs and .wasm
  /** WASM, not WebGPU: a 47 MB encoder needs no GPU, and a failed WebGPU start can leave ONNX
   * Runtime unable to start WASM in the same page */
  device: "wasm",
  queryPrefix: "", // as in training (export.json); this model takes queries and names as they are
  docPrefix: "",
  /** @type {number | null} WASM threads; null: ONNX Runtime's default */
  threads: null,
  catalogueUrl: "./catalogue.json",
  indexUrl: "./index.json",
  k: 10,
  debounceMs: 350, // a typing pause before the search runs
  debug: false,
  urlOptions: true,
  /** @type {string | null} e.g. "/artifacts/" to load an unpublished export during development */
  localModelPath: null,
  /** @type {Example[]} */
  examples: [
    { text: "gift for someone who loves baking", language: "English" },
    { text: "keep my tea warm", language: "English" },
    { text: "piggy bank", language: "English" },
    { text: "something to keep a child busy on a rainy day", language: "English" },
    { text: "prezent dla kogoś, kto lubi piec ciasta", language: "Polski" },
    { text: "Wärmflasche", language: "Deutsch" },
  ],
};

/**
 * Switches for support, read from the page URL: ?debug shows a timing log, ?local=/path/ loads an
 * export from this server instead of the Hub, ?threads=1 limits WASM threads.
 * @param {string} search location.search
 * @returns {Partial<SearchOptions>}
 */
export function readUrlOptions(search) {
  const params = new URLSearchParams(search);
  /** @type {Partial<SearchOptions>} */
  const out = {};
  if (params.has("debug")) out.debug = true;
  const local = params.get("local");
  if (local?.startsWith("/")) out.localModelPath = local;
  const threads = Number(params.get("threads"));
  if (Number.isInteger(threads) && threads > 0 && threads <= 16) out.threads = threads;
  return out;
}
