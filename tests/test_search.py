"""The scoreboard's own checks (friday-w11 m4). Run from the folder that holds search.py:

    python -m pytest

They use small made-up notes and a fake embedding model, so they need no network and no download (GitHub runs
them with the network switched off). Each message names the TODO to look at. Add one test of your own: an exact
code from your real notes, found first by keyword search.

monkeypatch is pytest's way to swap a value for one test and put it back afterwards.
"""
import importlib
import json

import pytest

import search
from eval import score

NOTES = {
    "chem.md": "Chem test moved to Thursday, room 12. Bring a calculator.",
    "locker.md": "Locker code B217. Do not tell Sam.",
    "pizza.md": "Pizza dough: flour, water, salt, yeast. Rest it for one hour.",
    "drive.md": "Driving test on Saturday at nine. Practise parking first.",
}


@pytest.fixture
def notes(monkeypatch):
    """The made-up notes above, in place of your notes folder, and a fresh index and fresh pins."""
    monkeypatch.setattr(search, "_pages", dict(NOTES))
    monkeypatch.setattr(search, "_index", None)
    monkeypatch.setattr(search, "_pins", None)


def fake_embed(calls):
    """A pretend embedding model: three numbers (school, food, codes), counting every text it is given."""
    def embed(texts):
        out = []
        for t in texts:
            calls.append(t)
            t = t.lower()
            out.append([t.count("test") + t.count("exam") + t.count("chem"), t.count("pizza") +
                       t.count("flour") + t.count("food"), t.count("code") + t.count("locker")])
        return out
    return embed


def test_import_does_no_heavy_work():
    fresh = importlib.reload(search)
    assert fresh._pages is None and fresh._pins is None and fresh._model is None, "rule from m3: import search must not read notes/, embed pages or load the model"


def test_load_notes_reads_every_note_in_the_folder(tmp_path):
    (tmp_path / "a.md").write_text("Alpha note", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Beta note", encoding="utf-8")
    (tmp_path / "skip.png").write_bytes(b"not a note")
    got = search.load_notes(str(tmp_path))
    assert got == {"a.md": "Alpha note",
                   "b.txt": "Beta note"}, f"TODO 1 in search.py: load_notes should read every .md and .txt file by name, got {got!r}"


def test_keyword_finds_an_exact_code_first(notes):
    got = search.keyword("locker B217", 5)
    assert got[:1] == [
        "locker.md"], f"TODO 2 and 3 in search.py: BM25 should put locker.md first for 'locker B217', got {got!r}"
    assert "pizza.md" not in search.keyword(
        "chem test", 5), "TODO 3: a page with no question word should be left out"


def test_meaning_embeds_the_pages_once_and_saves_them(notes, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(search, "embed", fake_embed(calls))
    monkeypatch.setattr(search, "PINS", str(tmp_path / "pins.json"))
    got = search.meaning("nervous about the exam", 2)
    assert got[:1] == [
        "chem.md"], f"TODO 5 in search.py: meaning search should put chem.md first for an exam question, got {got!r}"
    assert (tmp_path / "pins.json").exists(
    ), "TODO 4 in search.py: the page pins should be saved with json.dump into PINS"
    saved = json.loads((tmp_path / "pins.json").read_text(encoding="utf-8"))
    assert set(saved) == set(
        NOTES), f"TODO 4: PINS should hold one pin per page, by file name, got {sorted(saved)}"
    calls.clear()
    # as if FRIDAY had just started again
    monkeypatch.setattr(search, "_pins", None)
    search.meaning("where is my locker code?", 2)
    assert len(
        calls) == 1, f"TODO 4: on the second run the pages come from PINS, so only the question is embedded, but {len(calls)} texts were"


def test_rrf_gives_first_place_one_over_61():
    votes = search.rrf_scores([["a.md", "b.md"]])
    assert votes.get("a.md") == pytest.approx(
        1 / 61), f"TODO 6 in search.py: first place earns 1 / (60 + 1), got {votes!r}"
    assert votes.get("b.md") == pytest.approx(
        1 / 62), "TODO 6: second place earns 1 / (60 + 2)"


def test_a_page_in_both_lists_beats_a_page_in_one(monkeypatch):
    calls = []
    fusion_k = []

    def keyword(question):
        calls.append(("keyword", question))
        return ["solo.md", "both.md"]

    def meaning(question):
        calls.append(("meaning", question))
        return ["other.md", "both.md"]

    original_rrf = search.rrf_scores

    def rrf_scores(rankings, k=60):
        fusion_k.append(k)
        return original_rrf(rankings, k)

    monkeypatch.setattr(search, "keyword", keyword)
    monkeypatch.setattr(search, "meaning", meaning)
    monkeypatch.setattr(search, "rrf_scores", rrf_scores)
    got = search.hybrid("anything", 3)
    assert got[:1] == [
        "both.md"], f"TODO 6: both.md is in both lists, so it should come first, got {got!r}"
    assert calls == [("keyword", "anything"),
                     ("meaning", "anything")]
    assert fusion_k == [60]


def test_recall_and_mrr_match_hand_worked_examples():
    assert score.recall_at_k(["a", "b", "c"], ["c", "z"], 5) == pytest.approx(
        0.5), "TODO 7 in eval/score.py: one of two right pages found is 0.5"
    assert score.reciprocal_rank(["a", "b", "c"], ["b"]) == pytest.approx(
        0.5), "TODO 8 in eval/score.py: the first right page at position 2 scores 1/2"
    assert score.reciprocal_rank(
        ["a"], ["z"]) == 0.0, "TODO 8: no right page found scores 0"


def test_a_crash_counts_as_a_miss():
    def crashes(q, k):
        raise RuntimeError("boom")
    board = score.scoreboard(
        [{"question": "q", "files": ["a"]}], {"broken": crashes})
    assert board["broken"] == {"recall": 0.0, "mrr": 0.0}


def test_exact_code_from_my_notes_found_first(notes):
    got = search.keyword("B217", 5)
    assert got[:1] == ["locker.md"]
