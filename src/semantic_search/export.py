"""Export a model for the browser: pruned vocabulary, ONNX with pooling inside, weight-only int8.

    search-export --run runs/<dir> --out artifacts/<name> --revision <tag>

The graph takes (input_ids, attention_mask) and returns `sentence_embedding`, the pooled unit
vector, so the browser does no maths of its own. Writes the transformers.js layout
(`config.json`, tokenizer files, `onnx/model.onnx`, `onnx/model_quantized.onnx`), the catalogue
index the widget searches (`<out>/index.json`, copied to `--index` when given: int8 vectors of
every product, made with the int8 model the browser runs), `<out>/export.json`: sizes, the
agreement of int8 with PyTorch, the test scores of the browser model and its CPU latency, and
`<out>/parity.json`: the top ten of every test query, which `scripts/js-parity.mjs` checks the
widget against. CPU only.
"""

from __future__ import annotations

import base64
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from tokenizers import Tokenizer
from torch import nn

from semantic_search import vocab
from semantic_search.catalogue import load_catalogue
from semantic_search.cli import parser, prepare_console
from semantic_search.embed import Encoder, Pooling, pool
from semantic_search.evaluate import K, score
from semantic_search.files import read_json, write_json
from semantic_search.latency import median_ms
from semantic_search.quantize import quantize_weight_only_int8
from semantic_search.queries import load_labels, load_queries
from semantic_search.train import load_pairs

OPSET = 17


class ExportWrapper(nn.Module):
    """(input_ids, attention_mask) -> unit-length sentence embedding."""

    def __init__(self, model: nn.Module, pooling: Pooling):
        super().__init__()
        self.model, self.pooling = model, pooling

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return pool(hidden, attention_mask, self.pooling)


class OnnxEncoder:
    """The exported graph with the pruned tokenizer, as the browser runs them.

    Texts are cut at the model's maximum length, which the graph cannot go beyond; the widgets'
    input fields are too short to reach it.
    """

    def __init__(self, out: Path, file: str, prefixes: tuple[str, str], threads: int = 4):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(out / "onnx" / file), options, providers=["CPUExecutionProvider"]
        )
        self.tok = Tokenizer.from_file(str(out / "tokenizer.json"))
        limit = read_json(out / "tokenizer_config.json")["model_max_length"]
        self.tok.enable_truncation(max_length=limit)
        self.query_prefix, self.doc_prefix = prefixes

    def encode(self, texts: list[str], *, query: bool, batch_size: int = 64) -> np.ndarray:
        prefix = self.query_prefix if query else self.doc_prefix
        out = []
        for i in range(0, len(texts), batch_size):
            encs = self.tok.encode_batch([prefix + t for t in texts[i : i + batch_size]])
            width = max(len(e.ids) for e in encs)
            ids = np.ones((len(encs), width), dtype=np.int64)  # <pad> is id 1
            mask = np.zeros((len(encs), width), dtype=np.int64)
            for k, e in enumerate(encs):
                ids[k, : len(e.ids)], mask[k, : len(e.ids)] = e.ids, e.attention_mask
            out.append(self.session.run(None, {"input_ids": ids, "attention_mask": mask})[0])
        return np.concatenate(out)


def cpu_encoder(run: str) -> Encoder:
    enc = Encoder(run, attn="eager")  # traced SDPA attention ignores the padding mask
    enc.device = "cpu"
    enc.model.to("cpu").float().eval()
    return enc


def export_onnx(wrapper: ExportWrapper, path: Path) -> None:
    ids = torch.tensor([[0, 10, 4, 2, 1], [0, 6, 5, 9, 2]])
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]])
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (ids, mask),
            str(path),
            input_names=["input_ids", "attention_mask"],
            output_names=["sentence_embedding"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "sentence_embedding": {0: "batch"},
            },
            opset_version=OPSET,
            dynamo=False,
            do_constant_folding=True,
        )
    onnx.checker.check_model(str(path))


def used_ids(enc: Encoder) -> set[int]:
    """Every piece the catalogue and the training queries are split into."""
    s = enc.spec
    texts = [s.doc_prefix + c.name for c in load_catalogue()]
    texts += [s.query_prefix + q for q, _ in load_pairs()]
    return {i for row in enc.tokenizer(texts)["input_ids"] for i in row}


def int8(vectors: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(vectors * 127), -127, 127).astype(np.int8)


def index_json(vectors: np.ndarray, ids: list[str], model: dict[str, Any]) -> dict[str, Any]:
    """Unit vectors as int8 (x 127) in base64, row i = catalogue product ids[i]."""
    q = int8(vectors)
    return {
        "model": model,
        "dim": int(vectors.shape[1]),
        "scale": 1 / 127,
        "ids": ids,
        "vectors": base64.b64encode(q.tobytes()).decode("ascii"),
    }


def export(
    run: str, out: Path, top: int, model_ref: dict[str, str], index_copy: Path | None
) -> dict[str, Any]:
    ref, enc = cpu_encoder(run), cpu_encoder(run)  # ref keeps the full vocabulary
    spec, hf_tok = enc.spec, enc.tokenizer
    full = json.loads(hf_tok.backend_tokenizer.to_str())
    kept = vocab.kept_ids(full, used_ids(enc), top, hf_tok.all_special_ids)

    model = enc.model
    old = model.get_input_embeddings()
    assert isinstance(old, nn.Embedding)
    new = nn.Embedding(len(kept), old.embedding_dim, padding_idx=1)
    new.weight.data = old.weight.data[torch.tensor(kept)].clone()
    model.set_input_embeddings(new)
    model.config.vocab_size = len(kept)

    shutil.rmtree(out, ignore_errors=True)
    (out / "onnx").mkdir(parents=True)
    model.config.save_pretrained(out)
    hf_tok.save_pretrained(out)  # tokenizer_config.json and special_tokens_map.json
    for extra in ("sentencepiece.bpe.model", "tokenizer.json"):
        (out / extra).unlink(missing_ok=True)
    new_of_old = {old: new for new, old in enumerate(kept)}
    config = read_json(out / "tokenizer_config.json")
    config["added_tokens_decoder"] = {
        str(new_of_old[int(i)]): v for i, v in config.get("added_tokens_decoder", {}).items()
    }
    write_json(out / "tokenizer_config.json", config)
    pruned = vocab.prune(full, kept)
    (out / "tokenizer.json").write_text(json.dumps(pruned, ensure_ascii=False), encoding="utf-8")

    files = {n: out / "onnx" / n for n in ("model.onnx", "model_quantized.onnx")}
    export_onnx(ExportWrapper(model, spec.pooling).eval(), files["model.onnx"])
    quantized = quantize_weight_only_int8(files["model.onnx"], files["model_quantized.onnx"])

    catalogue, queries, labels = load_catalogue(), load_queries(), load_labels()
    names, ids = [c.name for c in catalogue], [c.id for c in catalogue]
    browser = OnnxEncoder(out, "model_quantized.onnx", (spec.query_prefix, spec.doc_prefix))
    docs = browser.encode(names, query=False)
    shipped = int8(docs).astype(np.float32)  # the index the widget searches, x 127

    def rank(texts: list[str]) -> list[list[int]]:
        s = browser.encode(texts, query=True) @ shipped.T
        return [list(map(int, np.argsort(-row, kind="stable")[:K])) for row in s]

    scores, rankings = score(rank, queries, ids, labels)
    write_json(out / "parity.json", rankings)
    probe = [q.text["en"] for q in queries] + names[:200]
    cos = np.sum(ref.encode(probe, query=True) * browser.encode(probe, query=True), axis=1)

    write_json(out / "index.json", index_json(docs, ids, model_ref))
    if index_copy:
        index_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(out / "index.json", index_copy)
    one = [queries[0].text["en"]]
    stats: dict[str, Any] = {
        "run": Path(run).as_posix(),
        "model": model_ref,
        "vocab": [len(full["model"]["vocab"]), len(kept)],
        "top": top,
        "params": sum(p.numel() for p in model.parameters()),
        "quantized": quantized,
        "size_mb": {k: round(v.stat().st_size / 1e6, 1) for k, v in files.items()}
        | {"tokenizer.json": round((out / "tokenizer.json").stat().st_size / 1e6, 1)},
        "index_mb": round((out / "index.json").stat().st_size / 1e6, 2),
        "int8_vs_pytorch_cosine": {"min": float(cos.min()), "mean": float(cos.mean())},
        "browser_scores": scores,
        "latency_ms_cpu_4_threads": median_ms(lambda: browser.encode(one, query=True)),
        "query_prefix": spec.query_prefix,
        "doc_prefix": spec.doc_prefix,
        "pooling": spec.pooling,
    }
    write_json(out / "export.json", stats)
    return stats


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--run", required=True, help="a run directory or a name in embed.SPECS")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--top", type=int, default=60000)
    p.add_argument("--index", type=Path, help="also copy the catalogue index here")
    p.add_argument("--model-id", default="balticml/multilingual-minilm-shop-search")
    p.add_argument("--revision", required=True, help="the Hub tag the widget will load")
    a = p.parse_args(argv)
    model_ref = {"id": a.model_id, "revision": a.revision}
    stats = export(a.run, a.out, a.top, model_ref, a.index)
    print(json.dumps({k: v for k, v in stats.items() if k != "browser_scores"}, indent=1))
    for lang, s in stats["browser_scores"].items():
        print(lang, f"hit@10 {s['hit']:.3f} precision@10 {s['precision']:.3f}")


if __name__ == "__main__":
    main()
