"""The passage index of the "Ask about Baltic ML" box, built from the site's own HTML.

    search-site-index ../website/public --model artifacts/<export>

Every page of every language is cut into passages: a card, a question with its answer,
otherwise a paragraph or a list item, each under the heading it belongs to. Header, footer and
navigation are left out. Each passage is embedded with the int8 model the browser runs and
written per language to `<public>/assets/ask/<lang>.json`, so rebuilding after a site change
keeps the box up to date. The box shows passages verbatim and generates nothing.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote

from semantic_search.cli import parser, prepare_console
from semantic_search.export import OnnxEncoder, int8
from semantic_search.files import read_json, write_json

SKIP = {"header", "footer", "nav", "script", "style", "svg", "template", "button", "summary"}
VOID = {"br", "img", "input", "link", "meta", "hr", "source", "wbr", "use", "path"}
WHOLE = {"card", "care", "facts", "metric", "feature", "entry"}  # one passage each
HEADINGS = {"h1", "h2", "h3"}
CHROME = {"btn", "link", "copied"}  # call-to-action links and copy feedback, not content
MIN_CHARS = 30  # for a stray paragraph; a card or a question with its answer always counts


@dataclass
class Node:
    tag: str
    classes: set[str]
    hidden: bool = False
    children: list[Node | str] = field(default_factory=list)
    parent: Node | None = None


class TreeBuilder(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("root", set())
        self.at = self.root

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        named = dict(attrs)
        classes = set((named.get("class") or "").split())
        node = Node(tag, classes, "hidden" in named, parent=self.at)
        self.at.children.append(node)
        if tag not in VOID:
            self.at = node

    def handle_endtag(self, tag: str) -> None:
        n: Node | None = self.at
        while n is not None and n.tag != tag:
            n = n.parent
        if n is not None and n.parent is not None:
            self.at = n.parent

    def handle_data(self, data: str) -> None:
        self.at.children.append(data)


def text_of(node: Node | str, *, drop_arrows: bool = True) -> str:
    if isinstance(node, str):
        return node
    if node.tag in SKIP or node.hidden or node.classes & CHROME:
        return ""
    if drop_arrows and node.tag == "a" and text_of(node, drop_arrows=False).strip().endswith("→"):
        return ""
    sep = " " if node.tag in {"p", "li", "div", "h1", "h2", "h3", "span", "br"} else ""
    return sep.join(text_of(c) for c in node.children) + sep


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def passages(html: str) -> list[tuple[str, str]]:
    """(heading, text) for every passage in the page's <main>."""
    builder = TreeBuilder()
    builder.feed(html)
    out: list[tuple[str, str, bool]] = []
    heading = ""

    def heading_in(node: Node) -> str:
        for c in node.children:
            if isinstance(c, Node):
                if c.tag in HEADINGS:
                    return clean(text_of(c))
                found = heading_in(c)
                if found:
                    return found
        return ""

    def strong_in(node: Node) -> str:
        for c in node.children:
            if isinstance(c, Node):
                if c.tag == "strong":
                    return clean(text_of(c))
                found = strong_in(c)
                if found:
                    return found
        return ""

    def eyebrow(node: Node) -> str:
        """The label of a "How it works" step: a div whose first child is a span.eyebrow."""
        first = next((c for c in node.children if isinstance(c, Node)), None)
        if node.tag == "div" and first and first.tag == "span" and "eyebrow" in first.classes:
            return clean(text_of(first))
        return ""

    def walk(node: Node, in_main: bool) -> None:
        nonlocal heading
        for c in node.children:
            if not isinstance(c, Node) or c.tag in SKIP:
                continue
            main = in_main or c.tag == "main"
            if not main:
                walk(c, False)
            elif c.tag in HEADINGS:
                heading = clean(text_of(c))
            elif c.classes & WHOLE or (c.tag == "div" and "faq-list" in node.classes) or eyebrow(c):
                own = heading_in(c) or eyebrow(c) or strong_in(c)
                text = clean(text_of(c))
                if own:
                    text = clean(text.replace(own, "", 1))
                out.append((own or heading, text, True))
            elif c.tag in {"p", "li"}:
                out.append((heading, clean(text_of(c)), False))
            else:
                walk(c, True)

    walk(builder.root, False)
    return [(h, t) for h, t, whole in out if t and (whole or len(t) >= MIN_CHARS)]


def link(url: str, text: str) -> str:
    """The page with a text fragment that scrolls to and marks the passage's first words."""
    start = " ".join(text.split()[:6])
    return f"{url}#:~:text={quote(start, safe='').replace('-', '%2D')}"  # "-" is syntax there


def languages(public: Path) -> set[str]:
    """The translated languages: the two-letter directories of the site."""
    return {p.name for p in public.iterdir() if p.is_dir() and len(p.name) == 2}


def pages(public: Path, lang: str, langs: set[str]) -> list[tuple[str, Path]]:
    """(url, file) of every page in `lang`; English lives at the root."""
    root = public if lang == "en" else public / lang
    out = []
    for f in sorted(root.rglob("index.html")):
        rel = f.parent.relative_to(root).as_posix()
        if lang == "en" and rel.split("/")[0] in langs:
            continue
        prefix = "" if lang == "en" else f"/{lang}"
        out.append((f"{prefix}/{'' if rel == '.' else rel + '/'}", f))
    return out


def build(public: Path, model: Path, out: Path | None = None) -> dict[str, int]:
    spec = read_json(model / "export.json")
    enc = OnnxEncoder(model, "model_quantized.onnx", (spec["query_prefix"], spec["doc_prefix"]))
    langs = languages(public)
    counts = {}
    for lang in ["en", *sorted(langs)]:
        rows = []
        for url, f in pages(public, lang, langs):
            seen = set()
            for heading, text in passages(f.read_text(encoding="utf-8")):
                if text not in seen:
                    seen.add(text)
                    rows.append({"title": heading, "text": text, "url": link(url, text)})
        vecs = enc.encode([f"{r['title']}: {r['text']}" for r in rows], query=False)
        write_json(
            (out or public / "assets" / "ask") / f"{lang}.json",
            {
                "model": spec.get("model", {}),
                "dim": int(vecs.shape[1]),
                "scale": 1 / 127,
                "passages": rows,
                "vectors": base64.b64encode(int8(vecs).tobytes()).decode("ascii"),
            },
        )
        counts[lang] = len(rows)
    return counts


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("public", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, help="default: <public>/assets/ask")
    a = p.parse_args(argv)
    print(build(a.public, a.model, a.out))


if __name__ == "__main__":
    main()
