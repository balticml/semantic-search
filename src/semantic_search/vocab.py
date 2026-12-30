"""A smaller vocabulary for the browser: the XLM-R tokenizer keeps 250,002 pieces in 100 languages.

Kept: the special tokens, every single character of the Latin, Greek and Cyrillic scripts and the
common symbols (so any word in the site's languages still splits into something), the `top` most
likely pieces of those scripts by the unigram model's own scores, and every piece the catalogue
and the training queries use. Pieces keep their order, so the specials stay at ids 0–3; the
model's embedding table is cut to the same rows, so the pruned tokenizer's ids index it directly.

Unigram tokenization is the most likely split under the piece scores. Dropping pieces never
changes a score, so a text whose full-vocabulary split uses only kept pieces is split exactly
the same way; any other text gets the best split the kept pieces allow. `export.py` measures
what that costs on the test queries, which play no part in choosing the pieces.
"""

from __future__ import annotations

import copy
import unicodedata
from collections.abc import Iterable
from typing import Any

SCRIPTS = ("LATIN", "GREEK", "CYRILLIC")


def in_scripts(piece: str) -> bool:
    """True when every character is ASCII, a letter of SCRIPTS, a digit, punctuation or space.

    Symbols below U+2C00 count too (currency, maths, arrows: €, £, ×, →); emoji and CJK signs not.
    """
    for ch in piece.replace("▁", ""):
        cat = unicodedata.category(ch)[0]
        if ch.isascii() or cat in "PNZ" or (cat == "S" and ord(ch) < 0x2C00):
            continue
        if not unicodedata.name(ch, "").startswith(SCRIPTS):
            return False
    return True


def kept_ids(
    tokenizer_json: dict[str, Any], used: Iterable[int], top: int, specials: Iterable[int]
) -> list[int]:
    vocab: list[list[Any]] = tokenizer_json["model"]["vocab"]
    allowed = [i for i, (piece, _) in enumerate(vocab) if in_scripts(piece)]
    chars = {i for i in allowed if len(vocab[i][0].replace("▁", "")) <= 1}
    best = sorted(allowed, key=lambda i: -vocab[i][1])[:top]
    return sorted(set(specials) | chars | set(best) | set(used))


def prune(tokenizer_json: dict[str, Any], kept: list[int]) -> dict[str, Any]:
    """tokenizer.json with only the `kept` pieces, renumbered in order."""
    out = copy.deepcopy(tokenizer_json)
    out["padding"] = out["truncation"] = None  # left over from batch calls; callers pad
    model = out["model"]
    new_of_old = {old: new for new, old in enumerate(kept)}
    model["vocab"] = [model["vocab"][i] for i in kept]
    model["unk_id"] = new_of_old[model["unk_id"]]
    for token in out.get("added_tokens", []):
        token["id"] = new_of_old[token["id"]]
    post = out.get("post_processor") or {}
    for special in post.get("special_tokens", {}).values():
        special["ids"] = [new_of_old[i] for i in special["ids"]]
    if "cls" in post:
        post["cls"][1] = new_of_old[post["cls"][1]]
        post["sep"][1] = new_of_old[post["sep"][1]]
    return out
