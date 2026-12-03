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
I used github codespace instead of running the sentence transofrmer on my laptop. 
here are the results: 

Scoreboard
searcher	recall@5	MRR
keyword	0.67	0.50
meaning	0.67	0.50
hybrid	1.00	0.57   

What surprised me: Hybrid search didn't just win by a little — it hit a perfect 1.00 recall, meaning it found every right page in the top 5. Keyword and meaning search each only got 0.67, so merging them fixed the blind spots each one had on its own.


Where keyword won: "What was the password or access code I saved for my project?" — BM25 found locker.md first because it matched the exact token "code".
Where meaning won: "What health symptoms or concerns have I previously written down?" — No exact words matched, but the vectors put health.md and running.md in the top results.
