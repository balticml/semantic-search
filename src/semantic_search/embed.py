"""Sentence embeddings from the candidate encoders, pooled and normalised as each model expects.

The browser runs the exported ONNX graph of the chosen model with the same pooling and the same
prefixes, so `Encoder` here is the reference the export is checked against.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

Pooling = Literal["mean", "cls"]


@dataclass(frozen=True)
class Spec:
    """How one model wants its text: the pooling and the prefixes for queries and documents."""

    model_id: str
    pooling: Pooling
    query_prefix: str = ""
    doc_prefix: str = ""


SPECS: dict[str, Spec] = {
    "e5-small": Spec("intfloat/multilingual-e5-small", "mean", "query: ", "passage: "),
    "e5-base": Spec("intfloat/multilingual-e5-base", "mean", "query: ", "passage: "),
    "granite-107m": Spec("ibm-granite/granite-embedding-107m-multilingual", "cls"),
    "minilm-l12": Spec("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "mean"),
}


def spec_of(name: str) -> Spec:
    """A name in SPECS, or a fine-tuned run directory with its `spec.json`."""
    if name in SPECS:
        return SPECS[name]
    s = json.loads((Path(name) / "spec.json").read_text(encoding="utf-8"))
    return Spec(str(Path(name) / "model"), s["pooling"], s["query_prefix"], s["doc_prefix"])


def pool(hidden: torch.Tensor, mask: torch.Tensor, how: Pooling) -> torch.Tensor:
    """One unit-length vector per row: the first token, or the mean over real tokens."""
    if how == "cls":
        vec = hidden[:, 0]
    else:
        m = mask.unsqueeze(-1).to(hidden.dtype)
        vec = (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
    return torch.nn.functional.normalize(vec, dim=-1)


class Encoder:
    """A candidate model on the GPU when there is one; `encode` returns float32 unit vectors."""

    def __init__(self, name: str, max_length: int = 64, attn: str = "sdpa") -> None:
        self.spec = spec_of(name)
        self.max_length = max_length
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(self.spec.model_id)
        self.model = (
            AutoModel.from_pretrained(self.spec.model_id, attn_implementation=attn)
            .to(self.device)
            .eval()
        )

    @torch.inference_mode()
    def encode(self, texts: list[str], *, query: bool, batch_size: int = 256) -> np.ndarray:
        prefix = self.spec.query_prefix if query else self.spec.doc_prefix
        out = []
        for i in range(0, len(texts), batch_size):
            batch = [prefix + t for t in texts[i : i + batch_size]]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**enc).last_hidden_state
            out.append(pool(hidden, enc["attention_mask"], self.spec.pooling).float().cpu())
        return torch.cat(out).numpy()
