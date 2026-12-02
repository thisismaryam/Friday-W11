"""FRIDAY's search scoreboard (week 11, friday-w11 m4).

    python eval/score.py

Runs keyword, meaning and hybrid search on every question in eval/questions.json and prints recall@5 and MRR
for each, as a table you can paste into your README. A question with no answer files is left out of the
averages and counted on its own line. A searcher that crashes on a question scores 0 on it.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# so "import search" finds search.py when this file runs as a script
sys.path.insert(0, ROOT)
import search  # noqa: E402

QUESTIONS = os.path.join(ROOT, "eval", "questions.json")


def recall_at_k(results, right, k=5):
    """Of the right pages, the share found in the top k (lab-s3v2-score-search)."""
    right = set(right)
    if not right:
        return 0.0
    found = set(results[:k]) & right
    return len(found) / len(right)


def reciprocal_rank(results, right):
    """1 / the position of the FIRST right page, positions from 1; 0 when none is found."""
    right = set(right)
    for place, name in enumerate(results, start=1):
        if name in right:
            return 1.0 / place
    return 0.0


def scoreboard(questions, searchers, k=5):
    """{name: {"recall": ..., "mrr": ...}} over the questions that have answer files."""
    scored = [q for q in questions if q["files"]]
    board = {}
    for name, find in searchers.items():
        recalls, rrs = [], []
        for q in scored:
            try:
                results = find(q["question"], k)
            except Exception:  # noqa: BLE001  a crash is a miss, never a skip (deck s3-w11-d4, "skip-misses")
                results = []
            recalls.append(recall_at_k(results, q["files"], k))
            rrs.append(reciprocal_rank(results, q["files"]))
        n = max(1, len(scored))
        board[name] = {"recall": sum(recalls) / n, "mrr": sum(rrs) / n}
    return board


def main():
    with open(QUESTIONS, encoding="utf-8") as f:
        questions = json.load(f)
    board = scoreboard(questions, {
                       "keyword": search.keyword, "meaning": search.meaning, "hybrid": search.hybrid})
    print("| searcher | recall@5 | MRR |")
    print("|---|---|---|")
    for name, row in board.items():
        print(f"| {name} | {row['recall']:.2f} | {row['mrr']:.2f} |")
    empty = [q["question"] for q in questions if not q["files"]]
    print(
        f"\n{len(empty)} questions have no answer in the notes (left out of the averages).")


if __name__ == "__main__":
    main()
