"""FRIDAY's three searchers over your notes (week 11, friday-w11 m3).

    python search.py "when is the chem test?"     prints the top 5 file names from each searcher

keyword(question, k), meaning(question, k) and hybrid(question, k) each return note file names, best first.
Two rules from the quest, because our checker imports this file with no notes folder and no network:
nothing heavy happens at import time (the notes and the pins load on the first call), and hybrid calls
keyword() and meaning() by those names. Fill in the TODOs, then run python -m pytest.
"""
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

NOTES = "notes"            # your notes folder. If notes/ stays out of Git, point NOTES at "sample/" for your own runs
PINS = "pins.json"         # the page embeddings, saved once (add it to .gitignore if your notes are private)
MODEL = "all-MiniLM-L6-v2"

_pages = None    # {file name: text}, read on the first search, then kept
_index = None    # the BM25 counts, built once
_pins = None     # {file name: vector}, embedded once, then loaded from PINS
_model = None


def load_notes(folder=NOTES):
    """Every .md and .txt file in folder, as {file name: text}."""
    pages = {}
    # TODO 1 (deck s3-w11-d3, note "Pin once, keep the pins"): go through sorted(Path(folder).glob("*.md")) and then
    #   sorted(Path(folder).glob("*.txt")), and for each path p put p.read_text(encoding="utf-8") in pages[p.name].
    return pages


def pages():
    """The notes, read on the first call (never at import time), then kept."""
    global _pages
    if _pages is None:
        _pages = load_notes()
    return _pages


def tokenize(text):
    """Lowercase, keep runs of letters and digits, so B217 stays one word (the tokenizer from lab-s3v2-bm25)."""
    return re.findall(r"[a-z0-9]+", text.lower())


def build_index(notes):
    """Everything BM25 needs, counted once: {"N", "df", "tf", "len", "avgdl"}."""
    # TODO 2 (deck s3-w11-d2 and lab-s3v2-bm25): copy build_index from your BM25 lab. df counts PAGES:
    #   df.update(set(words)).
    return {"N": 0, "df": {}, "tf": {}, "len": {}, "avgdl": 0.0}


def bm25(question, page, index, k1=1.5, b=0.75):
    """One page's BM25 score for the question."""
    # TODO 3 (deck s3-w11-d2, fill "bm25-term", and lab-s3v2-bm25): for each different question word on the page,
    #   add rarity * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avgdl)),
    #   where rarity = math.log(1 + (N - df + 0.5) / (df + 0.5)).
    return 0.0


def keyword(question, k=5):
    """Keyword search (BM25): the k best file names, best first. Pages that share no word are left out."""
    global _index
    if _index is None:
        _index = build_index(pages())
    scored = [(name, bm25(question, name, _index)) for name in _index["tf"]]
    scored = [(name, s) for name, s in scored if s > 0]
    scored.sort(key=lambda x: (-x[1], x[0]))
    return [name for name, s in scored[:k]]


def embed(texts):
    """The free model: a list of texts in, a list of vectors (384 numbers each) out. The tests swap in a fake.
    sentence-transformers is imported here, inside the function, so `import search` stays light."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL)
    return _model.encode(list(texts)).tolist()


def cosine(a, b):
    """How closely two arrows point the same way (Season 1 week 4, and lab-s3v2-meaning-search)."""
    dot = sum(x * y for x, y in zip(a, b))
    la = math.sqrt(sum(x * x for x in a))
    lb = math.sqrt(sum(y * y for y in b))
    return 0.0 if la == 0 or lb == 0 else dot / (la * lb)


def page_pins():
    """{file name: vector} for every page: embedded once and saved in PINS, then loaded from PINS."""
    global _pins
    if _pins is None:
        _pins = {}
        # TODO 4 (deck s3-w11-d3, note "Pin once, keep the pins"): if Path(PINS) exists, load it with json.load and,
        #   when its names match the pages you have now, keep it in _pins. Otherwise embed every page in one call,
        #   embed([text for each page]), put {name: vector} in _pins, and save it with json.dump into PINS.
    return _pins


def meaning(question, k=5):
    """Meaning search: the k file names whose pins point most like the question's, best first."""
    # TODO 5 (deck s3-w11-d3, spot "worst-first", and lab-s3v2-meaning-search): embed the question (one text), score
    #   every pin in page_pins() with cosine, sort with the highest first, and return the top k names.
    return []


def rrf_scores(rankings, k=60):
    """Reciprocal rank fusion: a page at place p (1 = best) in a list earns 1 / (k + p); add its votes up."""
    votes = {}
    # TODO 6 (deck s3-w11-d5, fill "rrf-fill", and lab-s3v2-hybrid-budget): for each ranking, go through it with
    #   enumerate(ranking, start=1) and add 1 / (k + place) to votes[page]. A page listed twice in one ranking
    #   counts once, at its first place.
    return votes


def hybrid(question, k=5, depth=50):
    """Hybrid search: keyword and meaning merged by place with RRF (k = 60), the k best file names."""
    votes = rrf_scores([keyword(question, depth), meaning(question, depth)], k=60)
    fused = sorted(votes.items(), key=lambda x: (-x[1], x[0]))
    return [name for name, v in fused[:k]]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:])
    if not question:
        sys.exit('Ask a question: python search.py "when is the chem test?"')
    if not os.path.isdir(NOTES):
        sys.exit(f"No {NOTES}/ folder here: copy your notes into it (one file per note), or change NOTES at the top")
    for name, search in (("keyword", keyword), ("meaning", meaning), ("hybrid", hybrid)):
        print(f"{name}: " + ", ".join(search(question, 5)))
