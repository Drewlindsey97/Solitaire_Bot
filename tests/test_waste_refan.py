"""The game re-fans the last 3 waste cards after every waste play."""
from freecell_solver import State, UNKNOWN, apply_move
from solitaire_auto_bot import next_fan_count, waste_fan_from_state, WASTE_FAN_X


def state(waste):
    cols = [[("K", "S")], [("9", "S")], [], [], [], [], []]
    return State(cols, waste, 10, 24, {"C": 2, "S": 1})


def test_playing_two_of_three_refans_older_cards():
    # Live 2026-12-06: waste [.., 4C, 10D, 3C]; after 3C and 10D are played
    # the 4C is the top card in the RIGHTMOST slot, not left at x=475.
    s = state([UNKNOWN, UNKNOWN, ("4", "C"), ("10", "D"), ("3", "C")])
    fan = 3
    for move in (("waste_to_found", ("3", "C")), ("waste_to_col", 1, ("10", "D"))):
        s = apply_move(s, move)
        fan = next_fan_count(fan, move, s)
    board_waste = waste_fan_from_state(s, fan)
    assert fan == 3
    assert board_waste[-1]["rank"] == "4" and board_waste[-1]["x"] == WASTE_FAN_X[2]
    assert board_waste[0]["rank"] == "?"


def test_short_waste_shows_only_what_is_left():
    s = state([("7", "H"), ("2", "S"), ("9", "D")])
    s2 = apply_move(s, ("waste_to_col", 0, ("9", "D")))
    assert next_fan_count(3, ("waste_to_col", 0, ("9", "D")), s2) == 2
