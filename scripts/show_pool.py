"""Print the pooled products of some queries, as they were judged.

uv run python scripts/show_pool.py q01 q02 ...
"""

import sys

from semantic_search.catalogue import load_catalogue
from semantic_search.cli import prepare_console
from semantic_search.files import read_json
from semantic_search.queries import load_queries

prepare_console()
names = {p.id: p.name for p in load_catalogue()}
pool = read_json("data/pool.json")
queries = {q.id: q for q in load_queries()}
for qid in sys.argv[1:]:
    q = queries[qid]
    print(f"## {qid}: {q.text['en']}\nRule: {q.relevant}")
    for i in sorted(pool[qid], key=lambda i: names[i]):
        print(f"{i}\t{names[i]}")
    print()
