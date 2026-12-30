"""Training questions for the Ask box: what would a visitor ask that this passage answers.

    search-site-synth ../website/public --model gpt-oss:20b

The same model serves the shop search and the Ask box, and tuning it on product names alone
made it worse at matching questions with the site's passages. So a local LLM reads every English
passage of the site and writes questions it answers: four in English (a direct question, a
casual one, a few keywords, a business owner's worry) and one each in Polish, German, French and
Spanish. It never sees the Ask box's test questions. Runs against Ollama on this machine,
resumes where it stopped, writes `data/synth/site.jsonl`:
{"url", "title", "text", "queries": [{"lang", "text"}]}.
"""

from __future__ import annotations

import json
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from semantic_search.cli import parser, prepare_console
from semantic_search.site import languages, pages, passages
from semantic_search.synth import ATTEMPTS, OLLAMA

OUT = Path("data/synth/site.jsonl")
FIELDS = {  # JSON field the LLM fills: (language, what it is asked for)
    "en_direct": ("en", "English, a direct question this passage answers"),
    "en_casual": ("en", "English, the same need asked casually, in other words"),
    "en_keywords": ("en", "English, two to five keywords a visitor might type instead"),
    "en_worry": ("en", "English, a business owner's worry or doubt this passage settles"),
    "pl": ("pl", "Polish, a natural question this passage answers"),
    "de": ("de", "German, a natural question this passage answers (Sie)"),
    "fr": ("fr", "French, a natural question this passage answers (vous)"),
    "es": ("es", "Spanish, a natural question this passage answers (usted)"),
}


def site_passages(public: Path) -> list[dict[str, str]]:
    """Every English passage of the site, each text once (the Ask index keeps one per page)."""
    out, seen = [], set()
    for url, f in pages(public, "en", languages(public)):
        for title, text in passages(f.read_text(encoding="utf-8")):
            if text not in seen:
                seen.add(text)
                out.append({"url": url, "title": title, "text": text})
    return out


def prompt(passage: dict[str, str]) -> str:
    asks = "\n".join(f"- {field}: {ask}" for field, (_, ask) in FIELDS.items())
    shape = ", ".join(f'"{field}": "..."' for field in FIELDS)
    return f"""A passage from the website of Baltic ML, a one-person machine learning studio that
builds small, private models for companies (page {passage["url"]}, under the heading
"{passage["title"]}"):

{passage["text"]}

Write questions a visitor of the site could type into a question box, which this passage
answers. Do not copy whole phrases from the passage; ask the way a visitor would.
{asks}

Answer with JSON only: {{{shape}}}"""


def parse(text: str) -> list[dict[str, str]] | None:
    try:
        item = json.loads(text[text.index("{") : text.rindex("}") + 1])
    except ValueError:
        return None
    queries = [
        {"lang": lang, "text": str(item.get(field, "")).strip()}
        for field, (lang, _) in FIELDS.items()
    ]
    queries = [q for q in queries if 0 < len(q["text"]) <= 160]
    return queries if len(queries) >= len(FIELDS) - 1 else None


def generate(passage: dict[str, str], model: str, client: httpx.Client) -> dict[str, Any] | None:
    seed = zlib.crc32(passage["text"].encode())
    for attempt in range(ATTEMPTS):
        response = client.post(
            OLLAMA,
            json={
                "model": model,
                "prompt": prompt(passage),
                "stream": False,
                "think": "low",
                "options": {"temperature": 0.8, "seed": seed + attempt, "num_ctx": 8192},
            },
        )
        response.raise_for_status()
        queries = parse(response.json()["response"])
        if queries is not None:
            return passage | {"queries": queries}
        print(f"{passage['url']} {passage['text'][:40]}: attempt {attempt + 1} did not parse")
    return None


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("public", type=Path)
    p.add_argument("--model", default="gpt-oss:20b")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args(argv)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(line)["text"] for line in OUT.read_text("utf-8").splitlines()}
    todo = [s for s in site_passages(a.public) if s["text"] not in done]
    print(f"{len(done)} passages done, {len(todo)} to go")
    with (
        httpx.Client(timeout=900) as client,
        ThreadPoolExecutor(a.workers) as pool,
        OUT.open("a", encoding="utf-8", newline="\n") as f,
    ):
        for row in pool.map(lambda s: generate(s, a.model, client), todo):
            if row is not None:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
