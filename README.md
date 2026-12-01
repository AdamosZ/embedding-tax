# embedding-tax

**Does a search model find the right passage as well in French as it does in English?**

Most retrieval systems (RAG, semantic search, FAQ bots) sit on an embedding model.
Those models are mostly trained on English. This repo measures how much accuracy
you lose when the same search runs in French, and when the question and the
documents are in different languages. It covers ten models: keyword search,
an English-only model, a French-only model and seven multilingual ones.

![Does search work as well in French?](results/chart.png)

## Findings

On 900 questions over 488 passages, every question and passage professionally
translated into both languages ([Belebele](https://huggingface.co/datasets/facebook/belebele)):

- **Good multilingual models pay a small but real French tax.** With the
  question and the passages both in French, the right passage comes first
  1.7 to 5.9 points less often than in English. That holds for all seven
  multilingual models, and every 95% CI excludes zero. The best,
  multilingual-e5-large, goes from 93.3% in English to 91.4% in French.
- **Bigger closes the gap.** In the e5 family the tax shrinks with size:
  small −4.0, base −2.8, large −1.9 points.
- **Keyword search barely cares about French, until the languages differ.**
  BM25 scores 80.6% in English and 77.6% in French. With an English question
  over French documents it drops to **15.6%**, a loss of 65.0 points. It
  needs shared words, and translation removes them.
- **An English-only embedding model is not a shortcut.** all-MiniLM-L6-v2
  scores 85.8% in English and 56.3% in French (−29.4 points).
- **A French-only model is not the fix either.** sentence-camembert-base is
  better in French than in English (+17.6 points), but at 61.2% it is still
  far below every multilingual model's French score except LaBSE's.

### Full results

`hit@1` = share of questions whose correct passage is ranked first among all
488, in %. Taxes are in points, with 95% paired bootstrap CIs over questions.

| Model | Type | EN→EN | FR→FR | EN→FR | FR→EN | French tax (FR→FR − EN→EN) | Cross-lingual (EN→FR − EN→EN) |
|---|---|---|---|---|---|---|---|
| multilingual-e5-large | multilingual | 93.3 | 91.4 | 91.3 | 88.7 | -1.9 [-3.2, -0.6] | -2.0 [-3.4, -0.6] |
| Qwen3-Embedding-0.6B | multilingual | 92.6 | 87.0 | 88.6 | 85.0 | -5.6 [-7.4, -3.7] | -4.0 [-5.7, -2.4] |
| multilingual-e5-base | multilingual | 92.1 | 89.3 | 87.6 | 82.7 | -2.8 [-4.6, -1.1] | -4.6 [-6.4, -2.8] |
| BGE-M3 | multilingual | 91.3 | 89.7 | 87.2 | 87.9 | -1.7 [-3.2, -0.2] | -4.1 [-5.9, -2.4] |
| multilingual-e5-small | multilingual | 90.8 | 86.8 | 83.1 | 80.2 | -4.0 [-6.0, -2.0] | -7.7 [-9.9, -5.7] |
| all-MiniLM-L6-v2 (English-only) | english-only | 85.8 | 56.3 | 54.2 | 37.9 | -29.4 [-32.7, -26.0] | -31.6 [-34.8, -28.3] |
| BM25 (keyword search) | lexical | 80.6 | 77.6 | 15.6 | 23.4 | -3.0 [-5.8, -0.4] | -65.0 [-68.0, -61.9] |
| paraphrase-multilingual-MiniLM-L12-v2 | multilingual | 77.9 | 72.7 | 73.0 | 72.1 | -5.2 [-8.0, -2.4] | -4.9 [-7.2, -2.4] |
| LaBSE | multilingual | 67.0 | 61.1 | 65.1 | 56.8 | -5.9 [-8.4, -3.3] | -1.9 [-3.9, +0.2] |
| sentence-camembert-base (French-only) | french-only | 43.7 | 61.2 | 32.1 | 40.0 | +17.6 [+14.3, +21.0] | -11.6 [-14.7, -8.3] |

EN→FR = English question, French passages. hit@5 and MRR@10 are in
[`results/results.csv`](results/results.csv), and every question's rank is in
[`results/per_question_ranks.csv.gz`](results/per_question_ranks.csv.gz).

## Method

- **Parallel data only.** Each question and passage exists in both languages
  (FLORES-200 passages, human-written questions, professional translation), so
  any difference comes from the language, not the content.
- **Retrieval, not reading comprehension.** Belebele is a multiple-choice
  benchmark. Here only the question is used, as a search query over all 488
  passages, and the gold passage is the one the question was written about.
- **Same settings for every model:** CPU, float32, max 512 tokens, normalised
  embeddings, cosine similarity. Each model gets the query/passage prefixes its
  authors recommend (`query: `/`passage: ` for e5, an instruction for Qwen3).
- **BM25:** `rank_bm25` with lowercase `\w+` tokens. No stemming and no
  stop-word list, so the setup is identical for both languages.
- **Ties count against the model.** A passage tied with the gold one ranks above it.
- **Uncertainty:** 2,000-sample percentile bootstrap over questions, paired
  (the same resampled questions in both conditions), with a fixed seed.

## Limitations

- Belebele questions are reading-comprehension questions about a known
  passage. They overlap with the passage more than real search queries do,
  which flatters every model, BM25 most of all.
- 488 passages make a small haystack. Absolute scores would drop with a
  million documents, while the gaps between languages are what this measures.
- The French side is professionally translated from English, so it is clean,
  slightly "translated" French. Native French text may behave differently.
- Only the French/English pair is tested here. Adding a language is one line
  in [`src/embedding_tax/data.py`](src/embedding_tax/data.py), since Belebele
  covers 122 languages.

## Run it

```bash
pip install -e ".[dev]"
python -m embedding_tax.run                       # all models, ~1 h on a laptop CPU
python -m embedding_tax.run --models bm25,me5-small
pytest -q
```

Add a model by adding one line to `REGISTRY` in
[`src/embedding_tax/models.py`](src/embedding_tax/models.py).

## Why

This is part of a series measuring what French costs in everyday AI tooling:
[tokenizer-tax](https://github.com/AdamosZ/tokenizer-tax) measures how many more
tokens French takes, and [Guichet](https://github.com/AdamosZ/Guichet) measures
cross-lingual retrieval over real French administrative documents. In Guichet,
keyword search was the weak link across languages, and the BM25 row above
reproduces that on clean, general-domain data.
