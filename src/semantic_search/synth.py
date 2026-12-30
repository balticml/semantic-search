"""Training queries for the catalogue, written by a local LLM: what would a shopper type.

    search-synth --model gpt-oss:20b

The catalogue has names and nothing else, so the model learns the shop from questions a local
LLM writes for each product: the product in other words, what it is for, an occasion it suits,
and the same in Polish, German, French and Spanish. The LLM sees product names only, never the
test queries. Runs against Ollama on this machine (no API, no cost), resumes where it stopped,
writes `data/synth/queries.jsonl`: {"id": product id, "queries": [{"lang", "text"}]}. A query that
copies the product name is dropped, so a few products have six queries instead of seven.
"""

from __future__ import annotations

import json
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from semantic_search.catalogue import Product, load_catalogue
from semantic_search.cli import parser, prepare_console

OLLAMA = "http://localhost:11434/api/generate"
OUT = Path("data/synth/queries.jsonl")
FIELDS = {  # JSON field the LLM fills: (language, what it is asked for)
    "en_words": ("en", "English, the product in other everyday words, not copying its name"),
    "en_use": ("en", "English, what it is used for or the problem it solves"),
    "en_occasion": ("en", "English, a specific occasion or person it suits (not just 'gift')"),
    "pl": ("pl", "Polish, written natively, any of the three kinds above"),
    "de": ("de", "German, written natively, any of the three kinds above"),
    "fr": ("fr", "French, written natively, any of the three kinds above"),
    "es": ("es", "Spanish, written natively, any of the three kinds above"),
}
BATCH = 10
ATTEMPTS = 3


def prompt(products: list[Product]) -> str:
    lines = "\n".join(f"{p.id}: {p.name} (£{p.price:.2f})" for p in products)
    asks = "\n".join(f"- {field}: {ask}" for field, (_, ask) in FIELDS.items())
    shape = ", ".join(f'"{field}": "..."' for field in FIELDS)
    return f"""Products of a UK online gift and homeware shop (id: name, price):
{lines}

For each product, write search queries a shopper could type into the shop's search box and get
this product as a good result. 2 to 8 words each, lower case, natural, no brand names or prices.
{asks}

Answer with JSON only: {{"items": [{{"id": "...", {shape}}}]}}"""


def parse(text: str, products: list[Product]) -> list[dict[str, Any]] | None:
    try:
        items = {
            str(i["id"]): i
            for i in json.loads(text[text.index("{") : text.rindex("}") + 1])["items"]
        }
    except (ValueError, KeyError, TypeError):
        return None
    out = []
    for p in products:
        item = items.get(p.id)
        if not isinstance(item, dict):
            return None
        queries = []
        for field, (lang, _) in FIELDS.items():
            q = str(item.get(field, "")).strip().strip('"')
            if q and len(q) <= 80 and q.lower() != p.name.lower():  # else drop just this one
                queries.append({"lang": lang, "text": q})
        if len(queries) < len(FIELDS) - 1:  # one query may go, not more
            return None
        out.append({"id": p.id, "queries": queries})
    return out


def generate(products: list[Product], model: str, client: httpx.Client) -> list[dict[str, Any]]:
    seed = zlib.crc32(products[0].id.encode())
    for attempt in range(ATTEMPTS):
        response = client.post(
            OLLAMA,
            json={
                "model": model,
                "prompt": prompt(products),
                "stream": False,
                "think": "low",
                "options": {
                    "temperature": 0.8,
                    "seed": seed + attempt,
                    "num_predict": 6000,
                    "num_ctx": 8192,
                },
            },
        )
        response.raise_for_status()
        rows = parse(response.json()["response"], products)
        if rows is not None:
            return rows
        print(f"{products[0].id}: attempt {attempt + 1} did not parse")
    return []


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--model", default="gpt-oss:20b")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args(argv)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(line)["id"] for line in OUT.read_text("utf-8").splitlines()}
    todo = [c for c in load_catalogue() if c.id not in done]
    batches = [todo[i : i + BATCH] for i in range(0, len(todo), BATCH)]
    print(f"{len(done)} products done, {len(todo)} to go in {len(batches)} requests")
    with (
        httpx.Client(timeout=900) as client,
        ThreadPoolExecutor(a.workers) as pool,
        OUT.open("a", encoding="utf-8", newline="\n") as f,
    ):
        for rows in pool.map(lambda b: generate(b, a.model, client), batches):
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
