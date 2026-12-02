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

# your notes folder. If notes/ stays out of Git, point NOTES at "sample/" for your own runs
NOTES = "notes"
# the page embeddings, saved once (add it to .gitignore if your notes are private)
PINS = "pins.json"
MODEL = "all-MiniLM-L6-v2"

_pages = None    # {file name: text}, read on the first search, then kept
_index = None    # the BM25 counts, built once
_pins = None     # {file name: vector}, embedded once, then loaded from PINS
_model = None


def load_notes(folder=NOTES):
    """Every .md and .txt file in folder, as {file name: text}."""
    pages = {}
    for pattern in ("*.md", "*.txt"):
        for p in sorted(Path(folder).glob(pattern)):
            pages[p.name] = p.read_text(encoding="utf-8")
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
    tf = {}
    df = Counter()
    length = {}
    for name, text in notes.items():
        words = tokenize(text)
        tf[name] = Counter(words)
        df.update(set(words))
        length[name] = len(words)
    N = len(notes)
    avgdl = (sum(length.values()) / N) if N else 0.0
    return {"N": N, "df": dict(df), "tf": tf, "len": length, "avgdl": avgdl}


def bm25(question, page, index, k1=1.5, b=0.75):
    """One page's BM25 score for the question."""
    N = index["N"]
    df = index["df"]
    tf = index["tf"][page]
    dl = index["len"][page]
    avgdl = index["avgdl"] or 1.0
    score = 0.0
    for word in set(tokenize(question)):
        if word not in tf:
            continue
        f = tf[word]
        n = df.get(word, 0)
        rarity = math.log(1 + (N - n + 0.5) / (n + 0.5))
        score += rarity * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl))
    return score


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
        current = pages()
        if Path(PINS).exists():
            try:
                with open(PINS, encoding="utf-8") as f:
                    saved = json.load(f)
                if set(saved) == set(current):
                    _pins = saved
                    return _pins
            except (json.JSONDecodeError, OSError):
                pass
        names = list(current)
        vectors = embed([current[n] for n in names])
        _pins = dict(zip(names, vectors))
        try:
            with open(PINS, "w", encoding="utf-8") as f:
                json.dump(_pins, f)
        except OSError:
            pass
    return _pins


def meaning(question, k=5):
    """Meaning search: the k file names whose pins point most like the question's, best first."""
    pins = page_pins()
    if not pins:
        return []
    q_vec = embed([question])[0]
    scored = [(name, cosine(q_vec, vec)) for name, vec in pins.items()]
    scored.sort(key=lambda x: (-x[1], x[0]))
    return [name for name, s in scored[:k]]


def rrf_scores(rankings, k=60):
    """Reciprocal rank fusion: a page at place p (1 = best) in a list earns 1 / (k + p); add its votes up."""
    votes = {}
    for ranking in rankings:
        seen = set()
        for place, page in enumerate(ranking, start=1):
            if page in seen:
                continue
            seen.add(page)
            votes[page] = votes.get(page, 0.0) + 1.0 / (k + place)
    return votes


def recall_at_k(results, right, k=5):
    """Of the right pages, the share found in the top k (lab-s3v2-score-search)."""
    if not right:
        return 0.0
    return len(set(results[:k]) & set(right)) / len(set(right))


def reciprocal_rank(results, right):
    """1 / the position of the FIRST right page, positions from 1; 0 when none is found."""
    right = set(right)
    for place, name in enumerate(results, start=1):
        if name in right:
            return 1.0 / place
    return 0.0


def hybrid(question, k=5, depth=50):
    """Hybrid search: keyword and meaning merged by place with RRF (k = 60), the k best file names."""
    votes = rrf_scores(
        [keyword(question, depth), meaning(question, depth)], k=60)
    fused = sorted(votes.items(), key=lambda x: (-x[1], x[0]))
    return [name for name, v in fused[:k]]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:])
    if not question:
        sys.exit('Ask a question: python search.py "when is the chem test?"')
    if not os.path.isdir(NOTES):
        sys.exit(
            f"No {NOTES}/ folder here: copy your notes into it (one file per note), or change NOTES at the top")
    for name, search in (("keyword", keyword), ("meaning", meaning), ("hybrid", hybrid)):
        print(f"{name}: " + ", ".join(search(question, 5)))
