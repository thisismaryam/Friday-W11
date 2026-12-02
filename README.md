# FRIDAY finds things (week 11)

Search over my own notes: keyword search (BM25), meaning search (all-MiniLM-L6-v2) and hybrid search (RRF).
(Rewrite this page in your own words when you are done.)

## Run it

```
python -m pip install -r requirements.txt     # with uv: uv pip install -r requirements.txt
python -m pip install sentence-transformers   # with uv: uv pip install sentence-transformers
python -m pytest
python search.py "when is the chem test?"
python eval/score.py
```

`sentence-transformers` is a large download (it brings torch), and the model downloads on the first meaning
search. The tests use a fake model instead, so GitHub runs them with no download and no network.

Copy your own notes into `notes/` (one file per note) and replace the three examples. Write your 20 questions in
`eval/questions.json`.

## Scoreboard

Paste the table `python eval/score.py` prints here, and one sentence on what surprised you.

| searcher | recall@5 | MRR |
|---|---|---|
| keyword | (number) | (number) |
| meaning | (number) | (number) |
| hybrid | (number) | (number) |
