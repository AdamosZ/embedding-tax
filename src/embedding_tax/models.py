"""Embedding models under test. Add a model by adding one line to REGISTRY."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Model:
    key: str                 # short id used in results
    label: str               # name on the chart
    hf_id: str               # Hugging Face repo (or "bm25")
    group: str               # "multilingual", "english-only", "french-only", "lexical"
    query_prefix: str = ""
    passage_prefix: str = ""
    kwargs: dict = field(default_factory=dict)


QWEN_INSTRUCT = "Instruct: Given a question, retrieve the passage that answers it\nQuery: "

REGISTRY: list[Model] = [
    Model("bm25", "BM25 (keyword search)", "bm25", "lexical"),
    Model("minilm-en", "all-MiniLM-L6-v2 (English-only)", "sentence-transformers/all-MiniLM-L6-v2", "english-only"),
    Model("camembert-fr", "sentence-camembert-base (French-only)", "dangvantuan/sentence-camembert-base", "french-only"),
    Model("para-minilm", "paraphrase-multilingual-MiniLM-L12-v2", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "multilingual"),
    Model("labse", "LaBSE", "sentence-transformers/LaBSE", "multilingual"),
    Model("me5-small", "multilingual-e5-small", "intfloat/multilingual-e5-small", "multilingual", "query: ", "passage: "),
    Model("me5-base", "multilingual-e5-base", "intfloat/multilingual-e5-base", "multilingual", "query: ", "passage: "),
    Model("me5-large", "multilingual-e5-large", "intfloat/multilingual-e5-large", "multilingual", "query: ", "passage: "),
    Model("bge-m3", "BGE-M3", "BAAI/bge-m3", "multilingual"),
    Model("qwen3-0.6b", "Qwen3-Embedding-0.6B", "Qwen/Qwen3-Embedding-0.6B", "multilingual", QWEN_INSTRUCT, "",
          {"model_kwargs": {"dtype": "float32"}}),  # its default on CPU is bfloat16; keep all models in fp32
]

BY_KEY = {m.key: m for m in REGISTRY}
