from __future__ import annotations
import os
from functools import lru_cache
from .nlp import tokenize

TARGET = 10


@lru_cache(maxsize=1)
def lexicon() -> frozenset:
    p = os.path.join(os.path.dirname(__file__), "..", "data", "animals.txt")
    with open(p, encoding="utf-8") as f:
        return frozenset(l.strip().lower() for l in f if l.strip() and not l.startswith("#"))


def count_animals(text: str) -> dict:
    """Unique valid animals. Matches lemmas (unigrams) and lemma bigrams (e.g. 'polar bear', 'guinea pig')."""
    lex = lexicon()
    toks = [t for t in tokenize(text) if t.is_alpha]
    lem = [t.lemma_ for t in toks]
    raw = [t.text.lower() for t in toks]
    found, i = [], 0
    while i < len(lem):
        bi = {f"{lem[i]} {lem[i+1]}", f"{raw[i]} {raw[i+1]}"} if i + 1 < len(lem) else set()
        hit = next((b for b in bi if b in lex), None)
        if hit:
            found.append(hit); i += 2; continue
        for cand in (lem[i], raw[i]):
            if cand in lex:
                found.append(cand); break
        i += 1
    uniq = list(dict.fromkeys(found))
    return {"animals": uniq, "count": len(uniq), "target": TARGET}
