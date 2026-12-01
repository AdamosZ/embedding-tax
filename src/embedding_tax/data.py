"""Belebele (FLORES-200 passages + human-written questions), English and French test sets.

Every question and passage exists in both languages, professionally translated,
aligned row by row. That is what makes the comparison fair: same content, only
the language changes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Parallel:
    passages: dict[str, list[str]]   # lang -> passages (same order in both languages)
    questions: dict[str, list[str]]  # lang -> questions (same order in both languages)
    gold: np.ndarray                 # question i is answered by passage gold[i]


def load_belebele() -> Parallel:
    from datasets import load_dataset

    frames = {lang: load_dataset("facebook/belebele", cfg, split="test").to_pandas()
              for lang, cfg in [("en", "eng_Latn"), ("fr", "fra_Latn")]}
    en, fr = frames["en"], frames["fr"]
    assert (en.link == fr.link).all() and (en.question_number == fr.question_number).all(), "rows not aligned"

    links = list(dict.fromkeys(en.link))          # passage order = first appearance
    pid = {l: i for i, l in enumerate(links)}
    first = en.drop_duplicates("link").set_index("link")
    first_fr = fr.drop_duplicates("link").set_index("link")
    return Parallel(
        passages={"en": [first.loc[l, "flores_passage"] for l in links],
                  "fr": [first_fr.loc[l, "flores_passage"] for l in links]},
        questions={"en": en.question.tolist(), "fr": fr.question.tolist()},
        gold=en.link.map(pid).to_numpy(),
    )
