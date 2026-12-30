# semantic-search

Product search that understands what a customer means, in five languages, running in the
browser. A small multilingual sentence-embedding model (paraphrase-multilingual-MiniLM-L12-v2,
fine-tuned on the shop) against keyword search (BM25) on a real catalogue of 3,529 products,
measured on 80 hand-judged everyday queries in English, Polish, German, French and Spanish.
The same model answers questions about the site it runs on, with the site's own words, in the
"Ask about Baltic ML" box.

- Live demo: [balticml.eu/demos/semantic-search](https://balticml.eu/demos/semantic-search/)
- Model: [huggingface.co/balticml/multilingual-minilm-shop-search](https://huggingface.co/balticml/multilingual-minilm-shop-search)
  (ONNX int8, 46.7 MB plus a 2.5 MB tokenizer)
- Catalogue: the shop of balticml/recommendation-engine, [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
  (CC BY 4.0), product names and prices only

## The problem

A shop's search box matches words. "Gift for someone who loves baking" finds products named
"gift" or "baking", and a customer who writes in Polish to an English catalogue finds nothing.
Large language models understand both, at a price per query and with the query sent to
someone else's server. A sentence-embedding model of 47 MB compares the meaning of a query with
the meaning of every product name, in the visitor's browser, in a few milliseconds.

## Results

Hit@10: at least one relevant product among the first ten. Every row ranks the whole catalogue
for the same 80 queries, written in English and translated into Polish, German, French and
Spanish; the five languages share one set of judgements. No run or epoch was chosen on these
queries: the epoch comes from held-out training queries (with site questions in the training, the
mean of the shop's and the site's validation hit@10; the table prints the shop's), the weight of
the site questions also from the Ask dev questions. The tables are generated from the files in
`results/` (`search-report`).

<!-- RESULTS:BEGIN -->
**A relevant product in the first ten (hit@10, %), 80 queries per language**

| system | what | en | pl | de | fr | es | mean |
|---|---|---|---|---|---|---|---|
| keyword search | BM25 on product names | 81.2 | 7.5 | 3.8 | 21.2 | 10.0 | 24.8 |
| minilm-l12 | paraphrase-multilingual-MiniLM-L12-v2, as published | 88.8 | 76.2 | 72.5 | 76.2 | 71.2 | 77.0 |
| e5-small | multilingual-e5-small, as published | 90.0 | 67.5 | 67.5 | 73.8 | 62.5 | 72.2 |
| granite-107m | granite-embedding-107m-multilingual, as published | 87.5 | 48.8 | 61.3 | 62.5 | 62.5 | 64.5 |
| e5-base | multilingual-e5-base, as published | 92.5 | 63.7 | 76.2 | 70.0 | 70.0 | 74.5 |
| 20261107-003837-minilm-l12 | minilm-l12 fine-tuned, epoch 3 of 3, lr 2e-05, validation hit@10 68.6 | 96.2 | 86.2 | 82.5 | 85.0 | 81.2 | 86.2 |
| 20261107-004000-minilm-l12-5ep | minilm-l12 fine-tuned, epoch 4 of 5, lr 3e-05, validation hit@10 71.4 | 95.0 | 87.5 | 82.5 | 88.8 | 81.2 | 87.0 |
| 20261107-004208-minilm-l12-8ep | minilm-l12 fine-tuned, epoch 8 of 8, lr 5e-05, validation hit@10 73.6 | 95.0 | 87.5 | 83.8 | 86.2 | 88.8 | 88.2 |
| 20261107-004428-minilm-l12-12ep | minilm-l12 fine-tuned, epoch 8 of 12, lr 5e-05, validation hit@10 73.8 | 97.5 | 85.0 | 83.8 | 87.5 | 86.2 | 88.0 |
| 20261107-004704-e5-small | e5-small fine-tuned, epoch 3 of 3, lr 2e-05, validation hit@10 69.2 | 95.0 | 82.5 | 85.0 | 82.5 | 81.2 | 85.2 |
| 20261107-004749-e5-small-5ep | e5-small fine-tuned, epoch 5 of 5, lr 3e-05, validation hit@10 72.4 | 97.5 | 82.5 | 87.5 | 80.0 | 82.5 | 86.0 |
| 20261107-080750-minilm-l12-12ep-site2 | minilm-l12 fine-tuned, site questions x2, epoch 11 of 12, lr 5e-05, validation hit@10 74.3 | 97.5 | 88.8 | 85.0 | 86.2 | 87.5 | 89.0 |
| 20261107-081145-minilm-l12-12ep-site4 (shipped) | minilm-l12 fine-tuned, site questions x4, epoch 4 of 12, lr 5e-05, validation hit@10 73.1 | 97.5 | 90.0 | 83.8 | 87.5 | 90.0 | 89.8 |
| 20261107-081547-minilm-l12-12ep-site8 | minilm-l12 fine-tuned, site questions x8, epoch 7 of 12, lr 5e-05, validation hit@10 73.8 | 98.8 | 88.8 | 85.0 | 86.2 | 86.2 | 89.0 |

**Share of the first ten that is relevant (precision@10, %)**

| system | what | en | pl | de | fr | es | mean |
|---|---|---|---|---|---|---|---|
| keyword search | BM25 on product names | 40.9 | 3.0 | 0.5 | 6.4 | 1.9 | 10.5 |
| minilm-l12 | paraphrase-multilingual-MiniLM-L12-v2, as published | 48.9 | 36.2 | 32.9 | 37.4 | 35.8 | 38.2 |
| e5-small | multilingual-e5-small, as published | 53.2 | 22.4 | 26.4 | 27.7 | 27.7 | 31.5 |
| granite-107m | granite-embedding-107m-multilingual, as published | 39.2 | 15.1 | 23.5 | 25.1 | 25.8 | 25.8 |
| e5-base | multilingual-e5-base, as published | 53.4 | 25.6 | 29.8 | 29.1 | 31.0 | 33.8 |
| 20261107-003837-minilm-l12 | minilm-l12 fine-tuned, epoch 3 of 3, lr 2e-05, validation hit@10 68.6 | 63.3 | 46.6 | 47.0 | 50.0 | 49.7 | 51.3 |
| 20261107-004000-minilm-l12-5ep | minilm-l12 fine-tuned, epoch 4 of 5, lr 3e-05, validation hit@10 71.4 | 67.2 | 52.4 | 53.6 | 55.4 | 54.5 | 56.6 |
| 20261107-004208-minilm-l12-8ep | minilm-l12 fine-tuned, epoch 8 of 8, lr 5e-05, validation hit@10 73.6 | 66.2 | 50.5 | 56.2 | 56.9 | 56.2 | 57.2 |
| 20261107-004428-minilm-l12-12ep | minilm-l12 fine-tuned, epoch 8 of 12, lr 5e-05, validation hit@10 73.8 | 65.5 | 51.1 | 56.5 | 56.8 | 54.6 | 56.9 |
| 20261107-004704-e5-small | e5-small fine-tuned, epoch 3 of 3, lr 2e-05, validation hit@10 69.2 | 69.0 | 44.7 | 47.5 | 48.1 | 49.0 | 51.7 |
| 20261107-004749-e5-small-5ep | e5-small fine-tuned, epoch 5 of 5, lr 3e-05, validation hit@10 72.4 | 69.1 | 48.1 | 51.5 | 50.3 | 53.5 | 54.5 |
| 20261107-080750-minilm-l12-12ep-site2 | minilm-l12 fine-tuned, site questions x2, epoch 11 of 12, lr 5e-05, validation hit@10 74.3 | 64.5 | 51.6 | 57.5 | 56.6 | 54.8 | 57.0 |
| 20261107-081145-minilm-l12-12ep-site4 (shipped) | minilm-l12 fine-tuned, site questions x4, epoch 4 of 12, lr 5e-05, validation hit@10 73.1 | 66.0 | 53.1 | 55.1 | 56.9 | 56.1 | 57.5 |
| 20261107-081547-minilm-l12-12ep-site8 | minilm-l12 fine-tuned, site questions x8, epoch 7 of 12, lr 5e-05, validation hit@10 73.8 | 66.2 | 50.9 | 56.2 | 55.9 | 55.1 | 56.9 |

**hit@10 by kind of query (%)**

| query | language | keyword search | minilm-l12 as published | 20261107-081145-minilm-l12-12ep-site4 |
|---|---|---|---|---|
| a need or occasion (50) | en | 72.0 | 84.0 | 96.0 |
| a need or occasion (50) | pl | 8.0 | 84.0 | 98.0 |
| a product in other words (30) | en | 96.7 | 96.7 | 100.0 |
| a product in other words (30) | pl | 6.7 | 63.3 | 76.7 |

**Browser artifact (int8, pruned vocabulary)**

| export | vocabulary | int8 model | tokenizer | index | cosine to fp32 | hit@10 en | hit@10 pl | hit@10 de | hit@10 fr | hit@10 es | ORT CPU per query |
|---|---|---|---|---|---|---|---|---|---|---|---|
| top 60,000 (shipped) | 63,536 of 250,002 | 46.7 MB | 2.5 MB | 1.85 MB | 0.999 mean, 0.912 min | 97.5 | 90.0 | 83.8 | 88.8 | 86.2 | 1.8 ms |
| top 30,000 | 35,625 of 250,002 | 35.9 MB | 1.5 MB | 1.85 MB | 0.999 mean, 0.916 min | 97.5 | 87.5 | 81.2 | 87.5 | 82.5 | 1.8 ms |

**"Ask about Baltic ML", English site text (threshold chosen on dev)**

| model | threshold | set | questions | answerable | first passage right | right one in top 3 | right answer or right refusal |
|---|---|---|---|---|---|---|---|
| shipped | 0.38 | dev | 36 | 28 | 23 | 27 | 28 |
|  |  | test | 40 | 32 | 19 | 25 | 25 |
| v1.0.0, tuned on the shop alone | 0.46 | dev | 36 | 28 | 19 | 23 | 25 |
|  |  | test | 40 | 32 | 13 | 18 | 18 |
| minilm-l12 as published | 0.44 | dev | 36 | 28 | 22 | 24 | 29 |
|  |  | test | 40 | 32 | 14 | 23 | 18 |
<!-- RESULTS:END -->

In short: keyword search finds a relevant product for 81% of the English queries and for 4–21%
of the others; the shipped model, as the browser runs it, for 98% in English and 84–90% in the
other four languages. On questions about the site that played no part in any choice, a right
passage is among the model's top three for 25 of 32, against 18 for the first release (measured
on the site at the model's release: 88 English passages, 699 training questions). The box can
show fewer: it says it is not sure below the threshold and leaves out passages far under the
best one. In the page a search takes 36 ms (median of 30 queries, headless Chrome on a desktop PC,
`results/browser-latency.txt`): the query's vector and the comparison with every product.

## The benchmark

- **Queries.** 80 queries written by hand: 50 describe a need or an occasion ("something to
  keep a child busy on a rainy day", "keep my tea warm"), 30 name a product in other words than
  the catalogue does ("piggy bank" for "money box", "cupcake liners" for "cake cases"). Each has
  a one-sentence rule for what counts as relevant (`data/queries.jsonl`).
- **Judgements.** Candidates were pooled from every system in the table (the top 15 of each, in
  every language) and from a broad keyword sweep of the catalogue written with each query:
  17,021 query–product pairs. Each pair was judged by hand against the query's rule, from the
  product name, in rounds as systems were added (the published models in English, Polish and
  German first, then the fine-tuned runs in all five languages). 3,559 pairs are relevant
  (`data/labels.json`); a product outside the pool counts as not relevant (`data/pool.json`
  lists everything that was judged).
- **Who.** The queries, the rules and the judgements come from the author of this repo, who
  also wrote the prompt for the training queries. Judging saw pooled names, never a system's
  ranking, but the numbers are best read as an upper bound, as for any benchmark written by
  the team that builds the model.

## Reproduce

Python 3.11 or 3.12, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU for training (about a
minute per run on an RTX 5070 Ti) and [Ollama](https://ollama.com) for the training queries.

```bash
uv sync
uv run search-synth                        # data/synth/queries.jsonl: about 4 hours with gpt-oss:20b (committed)
uv run search-site-synth ../website/public # data/synth/site.jsonl: questions about the site, minutes (committed)
uv run search-train configs/minilm-l12-12ep-site4.yaml
uv run search-eval --models minilm-l12 e5-small granite-107m e5-base runs/<dir> ...
uv run search-export --run runs/<dir> --out artifacts/multilingual-minilm-shop-search --index artifacts/search/index.json --revision v1.1.0
uv run search-site-index ../website/public --model artifacts/multilingual-minilm-shop-search --out artifacts/ask
uv run search-ask --index artifacts/ask/en.json --model artifacts/multilingual-minilm-shop-search
uv run search-report --eval runs/<eval> --artifact artifacts/multilingual-minilm-shop-search --shipped runs/<dir>
```

`search-pool --out <file>` shows how the judged pool was built (it needs the fine-tuned runs);
`uv run python scripts/show_pool.py q01` prints the committed one for a query. The widget's own
code on the export, checked against Python query by query (the last run is in
`results/js-parity.txt`; `<dir>` is any directory outside the repo):

```bash
npm install --prefix <dir> @huggingface/transformers@4.3.1
node scripts/js-parity.mjs artifacts/multilingual-minilm-shop-search <dir>
```

### Development

```bash
uv run ruff check . && uv run ruff format --check .   # lint and format
uv run mypy                                           # strict: src, tests and scripts
uv run pytest                                         # CPU, seconds
node --test "web/*.test.js"                           # widget, BM25 parity with Python
npx prettier@3.3.3 --check "web/*.js"                 # widget format
npx -p typescript@5.6.3 tsc -p jsconfig.json          # widget JSDoc types
```

CI runs all of them, Python on 3.11 and 3.12 from the lockfile.

## Design

- **Fine-tuned on the shop, without labelled searches.** The catalogue has names and nothing
  else, and a new shop has no search logs. A local LLM (gpt-oss-20b) wrote seven short queries
  for every product: the product in other words, what it is for, an occasion it suits, and one
  each in Polish, German, French and Spanish; a query that copied the product name was dropped,
  which leaves 24,280 (six for 423 products). The model learns from them with in-batch
  negatives: every query has to find its own product name among the 128 names of its batch. The
  LLM saw product names only, never the test queries; 15 of the 400 test query texts, short ones
  such as "hot water bottle", occur among its queries all the same. A tenth of the names (20
  appear more than once in the catalogue), with all their queries, is held out; their hit@10
  chose the run and the epoch.
- **And on the site, for the Ask box.** Tuned on product names alone (v1.0.0), the model got
  worse at matching questions with the site's passages than MiniLM as published. So the same LLM
  read the site's 88 English passages and wrote eight questions each (four in English, one each
  in Polish, German, French and Spanish), 699 in all, which join the training four times over
  (`site_repeat`, chosen among 2, 4 and 8 on the held-out passages and the Ask dev questions).
  The shop search did not suffer: it gained a little.
- **Keyword search, done properly.** BM25 with the usual parameters over product names, English
  plurals folded: what a shop's search box does well. It is the right tool for a query in the
  catalogue's own words, and the table shows it: 97% on those in English.
- **A pruned vocabulary.** The tokenizer knows 250,002 pieces in a hundred languages. The export
  keeps the single characters of the Latin, Greek and Cyrillic scripts and the common symbols
  (€, £, →), the 60,000 most likely pieces of those scripts, and every piece the catalogue and
  the training queries use: 63,536 rows of the embedding table, a model of 46.7 MB instead of
  about 118 MB. Unigram tokenization picks the most likely split and dropping pieces changes no
  score, so a text whose split uses only kept pieces is split exactly as before; any other gets
  the best split left. The table shows the cost of going further: with 30,000 pieces, 35.9 MB,
  German falls from 83.8 to 81.2 and Spanish from 86.2 to 82.5.
- **Everything the browser needs is precomputed.** The graph pools and normalises inside, so the
  browser tokenises, runs one ONNX call and compares 3,529 int8 vectors (1.85 MB, made with the
  same int8 model). Python ranks with that same index, and `scripts/js-parity.mjs` checks that
  the widget's top ten matches Python's for all 400 test queries.
- **An "Ask" box that cannot make things up.** The same model on the site's own text: every page
  in every language is cut into passages (a card, a question with its answer, a
  paragraph), embedded at build time and shipped per language. The box shows up to three
  passages verbatim, each with a link to where it stands, or says it is not sure when the best
  match scores below 0.38. Two sets of written questions measure it, each with 8 about things
  the site does not cover: 36 in `data/ask_dev.jsonl` chose the method, the site weight and the
  threshold; 40 in `data/ask_test.jsonl` were written before any of that and only report. All
  of them, the few in Polish, German, French and Spanish included, are asked of the English
  passages; a visitor on a translated page searches that language's passages. One model for
  search and questions keeps the page at one download.

## Layout

```
src/semantic_search/
  catalogue.py   the shop's products
  queries.py     the test queries and their judgements
  bm25.py        keyword search (web/bm25.js is the same code)
  embed.py       the candidate models, pooling and prefixes
  synth.py       training queries from a local LLM
  site_synth.py  training questions about the site's passages, for the Ask box
  train.py       contrastive fine-tuning, epoch chosen on held-out products
  pool.py        candidates to judge, pooled from every system
  metrics.py     hit@10, precision@10 and reciprocal rank
  evaluate.py    every system on the test queries, per language and kind of query
  vocab.py       the pruned tokenizer
  quantize.py    weight-only int8 for the ONNX graph
  latency.py     median time of a call
  export.py      ONNX with pooling inside, int8, the catalogue index, browser scores
  site.py        the passage index of the Ask box, from the site's HTML
  ask.py         how well the Ask box answers on dev and test questions, and its threshold
  report.py      the README tables, from results/
  cli.py         argument parser and console set-up of every command
  files.py       JSON files and run directories
configs/         one YAML per training run
data/            catalogue, test queries, judgements, the judged pool, training queries
results/         what the README tables are generated from
scripts/         widget parity with Python, the judged pool of a query, the shared BM25 cases,
                 model publishing
tests/           pytest; bm25_cases.json is shared with web/bm25.test.js
web/             the widgets: search-widget.js (styles in search-widget.css), ask-widget.js
                 (styled by the page) and their modules
```

## Limitations

- Product names are all the model sees. A shop with descriptions and categories would give it
  more to go on, and keyword search too.
- Five languages measured. Other languages written in Latin, Greek or Cyrillic run through the
  same model, but nothing here says how well.
- One catalogue: a UK gift wholesaler with short product names. A different shop needs its own
  training queries and its own judged queries before any number here applies to it.
- One judge, judging from product names alone; some calls are matters of taste (is a cushion a
  housewarming gift?). Precision@10 depends on those calls more than hit@10 does.

## Licence

Code: Apache-2.0. Base model: paraphrase-multilingual-MiniLM-L12-v2 (Apache-2.0). Catalogue: UCI
Online Retail II, CC BY 4.0 (Chen, 2019).
