# FRIDAY finds things (Week 11)

Search over my own notes: keyword search (BM25), meaning search (all-MiniLM-L6-v2) and hybrid search (RRF). 

## What FRIDAY can find now
FRIDAY takes a natural language question and returns the five most relevant notes from my personal folder, ranking them best-first. It does this by combining exact word matching (BM25) with semantic meaning (embeddings) using Reciprocal Rank Fusion.

## How it works (Architecture)

![Architecture Diagram](docs/diagram.png)

```text
notes/*.md, *.txt
        │
        ▼
 load_notes() ──► pages {name: text}
        │
        ├──► build_index()  (once) ──► {df, tf, len, avgdl}
        │                                   │
        │                                   ▼
        │                            keyword(question)  ── BM25 ──► ranked list A
        │
        └──► embed()  (once) ──► pins.json {name: vector}
                                            │
                                            ▼
                                     meaning(question) ── cosine ──► ranked list B
                                            │
                    list A ─┐               │
                            ├──► rrf_scores(k=60) ──► hybrid(question) ──► top 5 files
                    list B ─┘
I used a GitHub Codespace for sentence-transformers; this laptop does not need to download or run the model.

Scoreboard

| searcher | recall@5 | MRR |
|---|---:|---:|
| keyword | 0.67 | 0.50 |
| meaning | 0.67 | 0.50 |
| hybrid | 1.00 | 0.57 |

These are the previous Codespaces results for the original three answerable questions. The answer key now has 20 answerable questions and three unanswerable ones, so rerun `python eval/score.py` in Codespaces before treating these numbers as results for the expanded set.

Keyword search is useful when a question repeats exact terms from a note; meaning search is useful when the question paraphrases the note. Compare a question where each wins after rescoring the expanded key.

Next week, FRIDAY should use the five returned pages as grounded context and cite the source filenames in its answer.
