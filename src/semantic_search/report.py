"""README tables from the files in `results/`; nothing in them is typed by hand.

    search-report --eval runs/<time>-eval --artifact artifacts/<export> --shipped runs/<dir>

Copies what the tables need into `results/` (committed: `runs/` and `artifacts/` are not), then
rewrites the block between `<!-- RESULTS:BEGIN -->` and `<!-- RESULTS:END -->` in README.md from
`results/` alone. Files of other experiments placed there by hand are shown when present:
`export-30k.json` (a smaller vocabulary), `ask-published.json` (the Ask box on MiniLM as
published) and `ask-v1.0.0.json` (on the first release, tuned on the shop alone).
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from semantic_search.cli import parser, prepare_console
from semantic_search.files import read_json, write_json
from semantic_search.queries import LANGUAGES, load_queries

README = Path("README.md")
RESULTS = Path("results")
BLOCK = re.compile(r"(<!-- RESULTS:BEGIN -->\n).*?(<!-- RESULTS:END -->)", re.S)
PUBLISHED = {
    "minilm-l12": "paraphrase-multilingual-MiniLM-L12-v2",
    "e5-small": "multilingual-e5-small",
    "granite-107m": "granite-embedding-107m-multilingual",
    "e5-base": "multilingual-e5-base",
}
KINDS = {"need": "a need or occasion", "words": "a product in other words"}


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def collect(eval_run: Path, artifact: Path, shipped: Path) -> None:
    (RESULTS / "runs").mkdir(parents=True, exist_ok=True)
    results = read_json(eval_run / "results.json")
    write_json(RESULTS / "eval.json", results)
    for name in results:
        if (Path("runs") / name / "summary.json").exists():
            shutil.copy(Path("runs") / name / "summary.json", RESULTS / "runs" / f"{name}.json")
    for name in ("export.json", "ask.json"):
        shutil.copy(artifact / name, RESULTS / name)
    write_json(RESULTS / "shipped.json", {"run": shipped.name})


def scores(result: dict[str, Any], key: str) -> list[str]:
    mean = sum(result[lang][key] for lang in LANGUAGES) / len(LANGUAGES)
    return [pct(result[lang][key]) for lang in LANGUAGES] + [pct(mean)]


def what(name: str, shipped: str) -> tuple[str, str]:
    if name == "keyword":
        return "keyword search", "BM25 on product names"
    if name in PUBLISHED:
        return name, f"{PUBLISHED[name]}, as published"
    s = read_json(RESULTS / "runs" / f"{name}.json")
    c = s["config"]
    site = f", site questions x{c['site_repeat']}" if c.get("site_repeat") else ""
    return (
        f"{name}{' (shipped)' if name == shipped else ''}",
        f"{c['base']} fine-tuned{site}, epoch {s['best_epoch']} of {c['epochs']}, lr {c['lr']}, "
        f"validation hit@10 {pct(s['best_val_hit10'])}",
    )


def overview(results: dict[str, Any], shipped: str, n: int) -> list[str]:
    head = ["system", "what", *LANGUAGES, "mean"]
    tables = []
    for key, title in (
        ("hit", f"A relevant product in the first ten (hit@10, %), {n} queries per language"),
        ("precision", "Share of the first ten that is relevant (precision@10, %)"),
    ):
        rows = [[*what(name, shipped), *scores(r, key)] for name, r in results.items()]
        tables += [f"**{title}**", "", table(head, rows), ""]
    return tables


def by_kind(results: dict[str, Any], shipped: str) -> list[str]:
    queries = load_queries()
    names = ["keyword", "minilm-l12", shipped]
    rows = []
    for kind, label in KINDS.items():
        n = sum(q.kind == kind for q in queries)
        for lang in ("en", "pl"):
            hits = [pct(results[name][lang][kind]["hit"]) for name in names]
            rows.append([f"{label} ({n})", lang, *hits])
    head = ["query", "language", "keyword search", "minilm-l12 as published", shipped]
    return ["**hit@10 by kind of query (%)**", "", table(head, rows), ""]


def browser() -> list[str]:
    head = ["export", "vocabulary", "int8 model", "tokenizer", "index", "cosine to fp32"]
    head += [f"hit@10 {lang}" for lang in LANGUAGES] + ["ORT CPU per query"]
    rows = []
    for name in ("export.json", "export-30k.json"):
        if not (RESULTS / name).exists():
            continue
        e = read_json(RESULTS / name)
        b = e["browser_scores"]
        rows.append(
            [
                f"top {e['top']:,}" + (" (shipped)" if name == "export.json" else ""),
                f"{e['vocab'][1]:,} of {e['vocab'][0]:,}",
                f"{e['size_mb']['model_quantized.onnx']} MB",
                f"{e['size_mb']['tokenizer.json']} MB",
                f"{e['index_mb']} MB",
                "{mean:.3f} mean, {min:.3f} min".format(**e["int8_vs_pytorch_cosine"]),
                *[pct(b[lang]["hit"]) for lang in LANGUAGES],
                f"{e['latency_ms_cpu_4_threads']:.1f} ms",
            ]
        )
    return ["**Browser artifact (int8, pruned vocabulary)**", "", table(head, rows), ""]


def ask() -> list[str]:
    head = ["model", "threshold", "set", "questions", "answerable", "first passage right"]
    head += ["right one in top 3", "right answer or right refusal"]
    rows = []
    for name, label in (
        ("ask.json", "shipped"),
        ("ask-v1.0.0.json", "v1.0.0, tuned on the shop alone"),
        ("ask-published.json", "minilm-l12 as published"),
    ):
        if not (RESULTS / name).exists():
            continue
        a = read_json(RESULTS / name)
        for part in ("dev", "test"):
            s = a[part]
            rows.append(
                [
                    label if part == "dev" else "",
                    f"{a['threshold']:.2f}" if part == "dev" else "",
                    part,
                    str(s["questions"]),
                    str(s["answerable"]),
                    str(s["first_passage_right"]),
                    str(s["right_passage_in_top_3"]),
                    str(s["correct_at_threshold"]),
                ]
            )
    title = '**"Ask about Baltic ML", English site text (threshold chosen on dev)**'
    return [title, "", table(head, rows)]


def render() -> str:
    results = read_json(RESULTS / "eval.json")
    shipped = read_json(RESULTS / "shipped.json")["run"]
    n = results["keyword"]["en"]["n"]
    lines = overview(results, shipped, n) + by_kind(results, shipped) + browser() + ask()
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--eval", type=Path, help="with --artifact and --shipped: refresh results/")
    p.add_argument("--artifact", type=Path)
    p.add_argument("--shipped", type=Path)
    a = p.parse_args(argv)
    refresh = [a.eval, a.artifact, a.shipped]
    if any(refresh) and not all(refresh):
        p.error("--eval, --artifact and --shipped go together")
    if a.eval:
        collect(a.eval, a.artifact, a.shipped)
    text = README.read_text(encoding="utf-8")
    if not BLOCK.search(text):
        raise SystemExit("README.md has no RESULTS block")
    block = render()
    README.write_text(
        BLOCK.sub(lambda m: m.group(1) + block + m.group(2), text), encoding="utf-8", newline="\n"
    )
    print(block)


if __name__ == "__main__":
    main()
