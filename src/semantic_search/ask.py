"""How well the "Ask about Baltic ML" box answers, and where its "not sure" threshold goes.

    search-ask --index artifacts/ask/en.json --model artifacts/<export>

Two sets of questions a visitor might ask, in English and a few in Polish, German, French and
Spanish, each with the passages that answer it (page and a piece of the text) or none when the
site cannot answer: `data/ask_dev.jsonl`, used to choose the method, the model and the threshold,
and `data/ask_test.jsonl`, written before any of those choices and used only to report. The box
shows the best passages when the best score reaches the threshold and says it is not sure
otherwise; the threshold is the one that gets the most dev questions right (answered with a right
passage first, or refused when there is none). All questions are asked of the index given (the
English one in the README); a visitor on a translated page searches that language's passages.
Writes `<model>/ask.json`, where the README report reads it.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np

from semantic_search.cli import parser, prepare_console
from semantic_search.export import OnnxEncoder
from semantic_search.files import read_json, write_json

QUESTIONS = {"dev": Path("data/ask_dev.jsonl"), "test": Path("data/ask_test.jsonl")}
GRID = [round(t, 2) for t in np.arange(0.2, 0.8, 0.01)]  # thresholds the widget can carry


def load_index(path: Path) -> tuple[list[dict[str, str]], np.ndarray]:
    index = read_json(path)
    raw = np.frombuffer(base64.b64decode(index["vectors"]), dtype=np.int8)
    return index["passages"], raw.reshape(-1, index["dim"]).astype(np.float32) * index["scale"]


def is_answer(passage: dict[str, str], answers: list[list[str]]) -> bool:
    page = passage["url"].split("#")[0]
    return any(page == url and piece in passage["text"] for url, piece in answers)


class Scored:
    """One set of questions against the index: best score, right passage first, in the top 3."""

    def __init__(
        self, rows: list[dict[str, Any]], scores: np.ndarray, passages: list[dict[str, str]]
    ) -> None:
        self.n = len(rows)
        self.best = scores.max(1)
        self.answerable = np.array([r["answer"] is not None for r in rows])
        ranked = np.argsort(-scores, axis=1)[:, :3]
        hits = [
            [r["answer"] is not None and is_answer(passages[int(i)], r["answer"]) for i in top]
            for r, top in zip(rows, ranked, strict=True)
        ]
        self.first = np.array([h[0] for h in hits])
        self.top3 = np.array([any(h) for h in hits])

    def correct(self, threshold: float) -> int:
        """Answered with a right passage first, or refused when the site has no answer."""
        return int(np.sum(np.where(self.best >= threshold, self.first, ~self.answerable)))

    def summary(self, threshold: float) -> dict[str, int]:
        return {
            "questions": self.n,
            "answerable": int(self.answerable.sum()),
            "first_passage_right": int(self.first.sum()),
            "right_passage_in_top_3": int(self.top3.sum()),
            "correct_at_threshold": self.correct(threshold),
        }


def evaluate(index: Path, model: Path) -> dict[str, Any]:
    spec = read_json(model / "export.json")
    enc = OnnxEncoder(model, "model_quantized.onnx", (spec["query_prefix"], spec["doc_prefix"]))
    passages, vecs = load_index(index)
    scored = {}
    for name, path in QUESTIONS.items():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        scores = enc.encode([r["q"] for r in rows], query=True) @ vecs.T
        scored[name] = Scored(rows, scores, passages)
    dev = scored["dev"]
    most = max(dev.correct(t) for t in GRID)
    plateau = [t for t in GRID if dev.correct(t) == most]
    threshold = plateau[len(plateau) // 2]  # the middle of the best plateau
    return {"threshold": threshold} | {name: s.summary(threshold) for name, s in scored.items()}


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, help="default: <model>/ask.json")
    a = p.parse_args(argv)
    result = evaluate(a.index, a.model)
    write_json(a.out or a.model / "ask.json", result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
