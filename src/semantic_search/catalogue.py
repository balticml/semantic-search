"""The shop catalogue: 3,529 products of UCI Online Retail II (CC BY 4.0)."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from semantic_search.files import read_json


class Product(NamedTuple):
    id: str
    name: str
    price: float


def load_catalogue(path: str | Path = "data/catalogue.json") -> list[Product]:
    return [Product(p["id"], p["name"], p["price"]) for p in read_json(path)]
