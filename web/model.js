/* Loading the embedding model with transformers.js and turning texts into unit vectors. The graph
   pools and normalises inside (output `sentence_embedding`), so this file only tokenises and pads.
   One load per model and revision, shared by every widget on the page (search and the Ask box). */

/**
 * @typedef {{ status: string, file?: string, loaded?: number, total?: number }} ProgressEvent
 * @typedef {(line: string) => void} Log
 * @typedef {{ embed: (texts: string[], query: boolean) => Promise<Float32Array[]> }} Encoder
 * @typedef {{ modelId: string, revision: string, transformersUrl: string, ortWasmUrl: string,
 *   queryPrefix: string, docPrefix: string, localModelPath: string | null, threads: number | null,
 *   device: string }} ModelOptions
 */

/** @type {Map<string, Promise<Encoder>>} */
const loaded = new Map();
/** @type {Set<(p: ProgressEvent) => void>} */
const listeners = new Set();

/**
 * Batches of token ids as flat int64 arrays, padded to the longest.
 * @param {number[][]} rows
 * @param {number} pad
 * @returns {{ ids: BigInt64Array, mask: BigInt64Array, width: number }}
 */
export function padBatch(rows, pad) {
  const width = Math.max(...rows.map((r) => r.length));
  const ids = new BigInt64Array(rows.length * width).fill(BigInt(pad));
  const mask = new BigInt64Array(rows.length * width);
  rows.forEach((row, k) => {
    row.forEach((id, i) => {
      ids[k * width + i] = BigInt(id);
      mask[k * width + i] = 1n;
    });
  });
  return { ids, mask, width };
}

/**
 * @param {ModelOptions} opts
 * @param {Log} log
 * @returns {Promise<Encoder>}
 */
async function load(opts, log) {
  log("importing transformers.js");
  const tf = await import(opts.transformersUrl);
  if (opts.localModelPath) {
    tf.env.allowLocalModels = true;
    tf.env.allowRemoteModels = false;
    tf.env.localModelPath = opts.localModelPath;
  }
  if (opts.threads) tf.env.backends.onnx.wasm.numThreads = opts.threads;
  if (opts.device === "wasm") {
    tf.env.backends.onnx.wasm.wasmPaths = { mjs: `${opts.ortWasmUrl}.mjs`, wasm: `${opts.ortWasmUrl}.wasm` };
  }
  const revision = opts.localModelPath ? "main" : opts.revision;
  const progress_callback = (/** @type {ProgressEvent} */ p) => {
    if (p.status === "initiate" || p.status === "done") log(`${p.status} ${p.file}`);
    for (const f of listeners) f(p);
  };
  const tokenizer = await tf.AutoTokenizer.from_pretrained(opts.modelId, { revision, progress_callback });
  const model = await tf.AutoModel.from_pretrained(opts.modelId, {
    revision,
    dtype: "q8",
    device: opts.device,
    progress_callback,
  });
  log(`model ready: ${opts.modelId}@${revision}`);
  const pad = tokenizer.pad_token_id ?? 1;

  /**
   * @param {string[]} texts
   * @param {boolean} query
   */
  async function embed(texts, query) {
    const prefix = query ? opts.queryPrefix : opts.docPrefix;
    const rows = texts.map((t) => Array.from(tokenizer.encode(prefix + t), Number));
    const { ids, mask, width } = padBatch(rows, pad);
    const dims = [rows.length, width];
    const out = await model({
      input_ids: new tf.Tensor("int64", ids, dims),
      attention_mask: new tf.Tensor("int64", mask, dims),
    });
    const data = /** @type {Float32Array} */ (out.sentence_embedding.data);
    const dim = data.length / rows.length;
    return rows.map((_, k) => data.slice(k * dim, (k + 1) * dim));
  }

  return { embed };
}

/**
 * The encoder for `opts.modelId` at `opts.revision`, loading it once.
 * @param {ModelOptions} opts
 * @param {(p: ProgressEvent) => void} [onProgress]
 * @param {Log} [log]
 * @returns {Promise<Encoder>}
 */
export function loadEncoder(opts, onProgress, log = () => {}) {
  if (onProgress) listeners.add(onProgress);
  const key = `${opts.modelId}@${opts.revision}@${opts.localModelPath ?? ""}`;
  let encoder = loaded.get(key);
  if (!encoder) {
    encoder = load(opts, log);
    loaded.set(key, encoder);
    encoder.catch(() => loaded.delete(key));
  }
  if (onProgress) encoder.finally(() => listeners.delete(onProgress)).catch(() => {});
  return encoder;
}
