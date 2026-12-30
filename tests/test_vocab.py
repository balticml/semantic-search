import json
from typing import Any

from tokenizers import Tokenizer, models, pre_tokenizers, processors

from semantic_search.vocab import in_scripts, kept_ids, prune

PIECES = [("<s>", 0.0), ("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0)]
PIECES += [("▁", -2.0), ("a", -3.0), ("b", -3.0), ("c", -3.0), ("▁ab", -1.0), ("▁abc", -1.5)]
PIECES += [("bc", -2.5), ("▁中", -1.0), ("中", -4.0), ("<mask>", 0.0)]


def tokenizer_json() -> dict[str, Any]:
    tok = Tokenizer(models.Unigram(PIECES, unk_id=3, byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.add_special_tokens(["<mask>"])  # id 13, the last piece, as in XLM-R
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    out: dict[str, Any] = json.loads(tok.to_str())
    return out


def test_scripts() -> None:
    assert in_scripts("▁€2,000")
    assert in_scripts("▁Gdańsk")
    assert in_scripts("▁Ελλάδα")
    assert in_scripts("▁Київ")
    assert not in_scripts("▁中")


def test_pruned_split_is_exact_when_the_pieces_are_kept() -> None:
    full = tokenizer_json()
    kept = kept_ids(full, used=[9], top=0, specials=[0, 1, 2, 3, 13])
    assert not {10, 11, 12} & set(kept)  # another script; "bc" is not a character, used or top
    small = Tokenizer.from_str(json.dumps(prune(full, kept)))
    big = Tokenizer.from_str(json.dumps(full))
    assert small.encode("abc").tokens == big.encode("abc").tokens == ["<s>", "▁abc", "</s>"]
    assert small.encode("ab").tokens == ["<s>", "▁", "a", "b", "</s>"]  # "▁ab" is gone
    assert small.token_to_id("<unk>") == 3


def test_specials_follow_the_renumbering() -> None:
    full = tokenizer_json()
    kept = kept_ids(full, used=[9], top=0, specials=[0, 1, 2, 3, 13])
    small = Tokenizer.from_str(json.dumps(prune(full, kept)))
    assert small.encode("abc").ids == [0, kept.index(9), 2]  # <s> ▁abc </s>
    assert small.token_to_id("<mask>") == kept.index(13) == len(kept) - 1
    assert small.encode("<mask>").ids == [0, len(kept) - 1, 2]
