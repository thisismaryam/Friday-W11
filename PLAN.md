# FRIDAY notes search plan

## Goal

Build a local search tool that returns the most useful note filenames for a question. Keep note loading, indexing, and model setup out of import time.

## Steps

1. Freeze varied questions and their answer filenames in `eval/questions.json` before comparing searchers. Include a few questions that have no answer in the notes.
2. Read Markdown and text notes once, then build the BM25 keyword index once.
3. Embed each note once and reuse its saved vector for meaning search.
4. Combine the two ranked lists with reciprocal rank fusion using `k = 60`.
5. Score keyword, meaning, and hybrid search with recall@5 and MRR; inspect misses as well as the aggregate scores.

## Answer key

The expected answer filenames are recorded alongside each question in `eval/questions.json`. Each listed file is an existing note in `notes/`; an empty `files` list means the notes do not contain an answer.

## Diagram

The current search flow is shown in [docs/diagram.png](docs/diagram.png) and summarized in the architecture section of the README.
