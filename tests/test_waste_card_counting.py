"""Covered waste cards: rank + glyph colour from the reader, suit by elimination."""
from pathlib import Path

from board_reader_lib import read_board
from freecell_solver import UNKNOWN
from solver_state import resolve_covered_waste, COVERED_RANK_MIN_SCORE

ROOT = Path(__file__).resolve().parents[1]


def covered(rank, color, score=0.95):
    return {"rank": rank, "suit": "?", "color": "?", "covered": True,
            "glyph_color": color, "rank_score": score}


def run(raw, cols=(), found=None):
    waste = [UNKNOWN] * len(raw)
    resolve_covered_waste(raw, [list(c) for c in cols], waste, found or {}, [])
    return waste


def test_other_candidate_face_up_in_a_column_pins_the_suit():
    assert run([covered("6", "RED")], cols=[[("6", "H")]]) == [("6", "D")]


def test_other_candidate_already_on_its_foundation_pins_the_suit():
    # Clubs foundation is up to 7, so the 5 of clubs is gone: a black 5 is 5S.
    assert run([covered("5", "BLACK")], found={"C": 6}) == [("5", "S")]


def test_two_live_candidates_stay_unknown():
    assert run([covered("6", "RED")]) == [UNKNOWN]


def test_both_candidates_elsewhere_stays_unknown():
    assert run([covered("6", "RED")], cols=[[("6", "H")], [("6", "D")]]) == [UNKNOWN]


def test_low_confidence_rank_is_not_used():
    raw = [covered("6", "RED", score=COVERED_RANK_MIN_SCORE - 0.05)]
    assert run(raw, cols=[[("6", "H")]]) == [UNKNOWN]


def test_unknown_glyph_colour_is_not_used():
    assert run([covered("6", "?")], cols=[[("6", "H")]]) == [UNKNOWN]


def test_resolved_card_counts_for_the_next_covered_card():
    # Two covered red 6s cannot both be 6D: the second stays unknown.
    raw = [covered("6", "RED"), covered("6", "RED")]
    assert run(raw, cols=[[("6", "H")]]) == [("6", "D"), UNKNOWN]


def test_fixture_covered_red_two_reads_as_two():
    # Before the 2/A corner templates this covered red 2 read as a 3 (0.77)
    # and card counting would have turned it into a wrong 3H.
    board = read_board(str(ROOT / "tests/fixtures/misread-heart-ace.png"))
    first, second = board["waste"][0], board["waste"][1]
    assert (first["rank"], first["glyph_color"]) == ("2", "RED")
    assert (second["rank"], second["glyph_color"]) == ("J", "BLACK")
