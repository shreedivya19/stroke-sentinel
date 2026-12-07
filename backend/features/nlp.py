"""Lazy, cached spaCy loader with a clearly-flagged regex fallback (used if the model is absent, e.g. in CI)."""
from __future__ import annotations
import re
from functools import lru_cache


class _Tok:
    def __init__(self, text, lemma, is_alpha, is_stop):
        self.text, self.lemma_, self.is_alpha, self.is_stop = text, lemma, is_alpha, is_stop


_STOP = set("a an the and or but if then so of to in on at for with is are was am be been i me my we you he she it they them this that these those do did does have has had not no yes um uh er like just very really also then than as by from up down out about into over after before".split())


def _naive_lemma(w):
    w = w.lower()
    for suf, rep in (("ies", "y"), ("ves", "f"), ("sses", "ss"), ("s", "")):
        if w.endswith(suf) and len(w) > len(suf) + 2 and not w.endswith("ss"):
            return w[: -len(suf)] + rep
    return w


@lru_cache(maxsize=1)
def get_nlp():
    try:
        import spacy
        return spacy.load("en_core_web_sm", disable=["parser", "ner"]), "spacy"
    except Exception:  # noqa: BLE001
        return None, "fallback"


def tokenize(text: str):
    nlp, kind = get_nlp()
    if nlp is not None:
        return [_Tok(t.text, t.lemma_.lower(), t.is_alpha, t.is_stop) for t in nlp(text)]
    return [_Tok(w, _naive_lemma(w), True, w.lower() in _STOP) for w in re.findall(r"[A-Za-z']+", text)]


def fluency_unique_words(text: str) -> int:
    """Verbal fluency = count of unique alphabetic, non-stopword lemmas."""
    return len({t.lemma_ for t in tokenize(text) if t.is_alpha and not t.is_stop and len(t.text) > 1})
