"""Fine-tune an embedding model on the shop: LLM-written queries paired with their products.

    search-train configs/minilm-l12-12ep.yaml

Contrastive training with in-batch negatives: in every batch each query has to find its own
product name among the batch's names. Products are keyed by name (20 names appear more than once
in the catalogue), so no batch holds two right answers and no name is both trained on and held out.
A tenth of the names, with all their queries, is kept out to pick the epoch: hit@10 of their
queries over every name in the catalogue. With `site_repeat` above zero, the questions about the
site's passages (`data/synth/site.jsonl`) join the training, repeated that many times per epoch
since there are few of them; a tenth of the passages is held out the same way, and the epoch is
chosen on the mean of the two hit@10s. The hand-judged test queries are not used.
Writes `runs/<time>-<name>/model/` (Hugging Face format, the best epoch), `spec.json` and
`summary.json`.
"""

from __future__ import annotations

import json
import random
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from semantic_search.catalogue import load_catalogue
from semantic_search.cli import parser, prepare_console
from semantic_search.embed import SPECS, Encoder, pool
from semantic_search.files import new_run_dir, write_json

SYNTH = Path("data/synth/queries.jsonl")
SITE = Path("data/synth/site.jsonl")
Pair = tuple[str, str]  # (query, document: a product name or "title: text" of a passage)


@dataclass(frozen=True)
class TrainConfig:
    name: str
    base: str  # a key of embed.SPECS
    epochs: int = 3
    lr: float = 2e-5
    batch_size: int = 128
    temperature: float = 0.05
    warmup: float = 0.1  # share of the steps with a linearly rising learning rate
    max_length: int = 64
    seed: int = 42
    site_repeat: int = 0  # copies of the site questions per epoch; 0 leaves them out


def held_out(name: str) -> bool:
    return zlib.crc32(name.encode()) % 10 == 0


def load_pairs() -> list[Pair]:
    """(query, product name) for every LLM-written query."""
    name_of = {c.id: c.name for c in load_catalogue()}
    rows = [json.loads(line) for line in SYNTH.read_text(encoding="utf-8").splitlines()]
    return [(q["text"], name_of[r["id"]]) for r in rows for q in r["queries"]]


def load_site_pairs() -> list[Pair]:
    """(question, "title: text") for every LLM-written question about a passage of the site."""
    rows = [json.loads(line) for line in SITE.read_text(encoding="utf-8").splitlines()]
    return [(q["text"], f"{r['title']}: {r['text']}") for r in rows for q in r["queries"]]


def batches(pairs: list[Pair], size: int, rng: random.Random) -> list[list[int]]:
    """Indices of `pairs` in batches where no document appears twice."""
    order = list(range(len(pairs)))
    rng.shuffle(order)
    out: list[list[int]] = []
    open_batches: list[tuple[list[int], set[str]]] = []
    for i in order:
        name = pairs[i][1]
        target = next((b for b in open_batches if name not in b[1]), None)
        if target is None:
            target = ([], set())
            open_batches.append(target)
        target[0].append(i)
        target[1].add(name)
        if len(target[0]) == size:
            out.append(target[0])
            open_batches.remove(target)
    out.extend(b[0] for b in open_batches if len(b[0]) > size // 2)
    return out


def schedule(step: int, steps: int, warmup: int) -> float:
    """Learning-rate factor: linear from 0 to 1 over `warmup` steps, then linear down to 0."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (steps - step) / max(1, steps - warmup))


def hit_at_10(enc: Encoder, queries: list[Pair], names: list[str]) -> float:
    docs = enc.encode(names, query=False)
    vecs = enc.encode([q for q, _ in queries], query=True)
    top = np.argsort(-(vecs @ docs.T), axis=1)[:, :10]
    row = {n: i for i, n in enumerate(names)}
    return float(np.mean([row[n] in t for (_, n), t in zip(queries, top, strict=True)]))


def split(site_repeat: int) -> tuple[list[str], list[Pair], list[Pair], list[Pair]]:
    """The site's documents, the training pairs, and the held-out shop and site pairs."""
    pairs = load_pairs()
    site = load_site_pairs() if site_repeat else []
    train = [p for p in pairs if not held_out(p[1])]
    train += [p for p in site if not held_out(p[1])] * site_repeat
    shop_val = [p for p in pairs if held_out(p[1])]
    site_val = [p for p in site if held_out(p[1])]
    return sorted({d for _, d in site}), train, shop_val, site_val


def train(cfg: TrainConfig, run: Path) -> dict[str, object]:
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    names = sorted({c.name for c in load_catalogue()})
    site_docs, train_pairs, val_pairs, site_val = split(cfg.site_repeat)
    plan = [batches(train_pairs, cfg.batch_size, rng) for _ in range(cfg.epochs)]
    steps = sum(map(len, plan))
    warmup = max(1, int(cfg.warmup * steps))

    enc = Encoder(cfg.base, cfg.max_length)
    spec, tok, model = enc.spec, enc.tokenizer, enc.model
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: schedule(s, steps, warmup))

    def embed(texts: list[str]) -> torch.Tensor:
        b = tok(
            texts, padding=True, truncation=True, max_length=cfg.max_length, return_tensors="pt"
        ).to(enc.device)
        with torch.autocast(enc.device, dtype=torch.bfloat16, enabled=enc.device == "cuda"):
            hidden = model(**b).last_hidden_state
        return pool(hidden.float(), b["attention_mask"], spec.pooling)

    def save() -> None:
        model.save_pretrained(run / "model")
        tok.save_pretrained(run / "model")

    def validate() -> dict[str, float]:
        out = {"val_hit10": hit_at_10(enc, val_pairs, names)}
        if site_val:
            out["val_site_hit10"] = hit_at_10(enc, site_val, site_docs)
        out["score"] = sum(out.values()) / len(out)
        return out

    history: list[dict[str, float]] = [{"epoch": 0} | validate()]
    print(history[-1])
    best = history[0]
    save()
    for epoch, epoch_batches in enumerate(plan, 1):
        model.train()
        losses = []
        for batch in epoch_batches:
            q = embed([spec.query_prefix + train_pairs[i][0] for i in batch])
            d = embed([spec.doc_prefix + train_pairs[i][1] for i in batch])
            logits = q @ d.T / cfg.temperature
            target = torch.arange(len(batch), device=enc.device)
            loss = torch.nn.functional.cross_entropy(logits, target)
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(loss.item())
        model.eval()
        history.append({"epoch": epoch, "loss": float(np.mean(losses))} | validate())
        print(history[-1])
        if history[-1]["score"] > best["score"]:
            best = history[-1]
            save()
    spec_json = {k: v for k, v in asdict(spec).items() if k != "model_id"}
    write_json(run / "spec.json", spec_json | {"base": spec.model_id})
    return {
        "config": asdict(cfg),
        "history": history,
        "best_epoch": int(best["epoch"]),
        "best_val_hit10": best["val_hit10"],
        "best_val_site_hit10": best.get("val_site_hit10"),
        "n_train": len(train_pairs),
        "n_val": len(val_pairs) + len(site_val),
    }


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("config", type=Path)
    a = p.parse_args(argv)
    cfg = TrainConfig(**yaml.safe_load(a.config.read_text(encoding="utf-8")))
    if cfg.base not in SPECS:
        raise SystemExit(f"unknown base {cfg.base}; one of {', '.join(SPECS)}")
    run = new_run_dir("runs", cfg.name)
    write_json(run / "summary.json", train(cfg, run))
    print(run)


if __name__ == "__main__":
    main()
