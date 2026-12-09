#!/usr/bin/env python3
import time
import sys
import os
import argparse
import math
from collections import deque
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from board_reader_lib import (
    read_board, read_board_image, gameplay_screen_reason, TABLEAU_X, TABLEAU_Y_TOP, COL_WIDTH,
    FOUNDATION_X, SLOT_Y, SLOT_W, SLOT_H,
    HIDDEN_CARD_H, STEP, STOCK_TOTAL, STOCK_TAP_X, STOCK_TAP_Y,
)
from freecell_solver import State, solve, apply_move, rank_val, UNKNOWN, RANK_ORDER
import race_policy
from solver_state import build_solver_state
from stock_history import StockHistory

from monte_carlo_solver import (
    choose_move_monte_carlo,
    print_statistics,
)

from logcat_monitor import LogcatMonitor, default_logcat_path
from session_logger import SessionLogger, default_session_log_path

import bridge
from frame_capture import BackgroundCapture, VideoScreenrecordCapture

# Max frames --debug-draws saves per run, so a long session can't fill the disk.
DEBUG_DRAW_LIMIT = 40

# ==============================================================================
# 1. CARD MAPPING & SUIT RESOLVER
# ==============================================================================
def assign_pseudo_suits(board):
    """
    Scans the board and assigns alternating suits (Spades/Clubs for Black,
    Hearts/Diamonds for Red) to each card. Modifies the card dictionaries in-place.
    """
    black_counts = {}
    red_counts = {}

    def process_card(card):
        if card is None or card.get("rank") == "?" or card.get("color") == "?":
            return
        # board_reader_lib now reads the real suit from the card's suit pip;
        # only fall back to alternating pseudo-suits when that read is
        # missing. Pseudo-suits are assigned by scan-order encounter, which
        # isn't stable across board-read cycles (a same-rank same-color
        # card can flip S<->C or H<->D between reads), causing solver
        # desync - a real suit read doesn't have that problem.
        if card.get("suit") in ("S", "H", "D", "C"):
            return
        rank = card["rank"]
        color = card["color"]
        
        if color == "BLACK":
            count = black_counts.get(rank, 0) + 1
            black_counts[rank] = count
            card["suit"] = "S" if count == 1 else "C"
        elif color == "RED":
            count = red_counts.get(rank, 0) + 1
            red_counts[rank] = count
            card["suit"] = "H" if count == 1 else "D"

    # Scan order: Foundation, Waste, then Tableau Columns (exposed cards first)
    for card in board.get("foundation", []):
        process_card(card)

    for card in board.get("waste", []):
        process_card(card)

    for col_idx in range(7):
        col_key = f"col{col_idx}"
        for card in board.get(col_key, []):
            process_card(card)

# ==============================================================================
# 2. COORDINATE RESOLUTION
# ==============================================================================
def find_foundation_slot(board, suit):
    """
    Foundation piles fill whichever of the 4 physical boxes is available -
    they aren't fixed to a suit ahead of time - so targeting one means
    finding whichever box already holds this suit, or (for that suit's
    Ace, its first card) the first empty box. Returns a FOUNDATION_X index,
    or None if no matching or empty box exists.
    """
    for i, c in enumerate(board["foundation"]):
        if c and c.get("suit") == suit:
            return i
    for i, c in enumerate(board["foundation"]):
        if c is None:
            return i
    return None


def get_element_coords(board, item_type, index, depth_from_bottom=0):
    """
    Calculates the exact center coordinate (x, y) for target slots or top cards.

    depth_from_bottom: for "col", how many cards up from the exposed bottom
    card to grab - 0 (default) is the bottom/last card, as for a
    single-card move. A multi-card run drag touches the card at the TOP
    of the run being moved (further up the column), so its depth is
    run_length - 1.
    """
    if item_type == "col":
        col_cards = board[f"col{index}"]
        num_cards = len(col_cards)
        x_center = TABLEAU_X[index] + COL_WIDTH / 2

        if num_cards == 0:
            # Empty column click target
            y_center = TABLEAU_Y_TOP + SLOT_H / 2
        else:
            # Find Y position of the card `depth_from_bottom` cards up from
            # the bottom-most revealed (exposed) card.
            hidden_count = sum(1 for c in col_cards if c.get("rank") == "?")
            revealed_count = num_cards - hidden_count
            y_edge = TABLEAU_Y_TOP + hidden_count * HIDDEN_CARD_H \
                + max(0, revealed_count - 1 - depth_from_bottom) * STEP
            # Only the bottom-most card (depth 0) renders at its full
            # height - every card above it in the stack is overlapped by
            # the one below it, so only a STEP-tall sliver is actually
            # visible/tappable there. Centering with the full SLOT_H
            # offset overshoots past that sliver into the next card's
            # territory - confirmed live: every multi-card run source
            # (depth_from_bottom > 0) was grabbing the card one position
            # below the intended one, and only single-card moves
            # (depth_from_bottom == 0, always the fully-visible bottom
            # card) were unaffected.
            band_height = SLOT_H if depth_from_bottom == 0 else STEP
            y_center = y_edge + band_height / 2
        return int(x_center), int(y_center)

    elif item_type == "waste":
        if not board["waste"]:
            return None
        top = board["waste"][-1]
        x_center = top["x"] + SLOT_W / 2
        y_center = SLOT_Y + SLOT_H / 2
        return int(x_center), int(y_center)

    elif item_type == "found":
        # index is the target suit here, not a physical slot number
        slot_idx = find_foundation_slot(board, index)
        if slot_idx is None:
            return None
        x_center = FOUNDATION_X[slot_idx] + SLOT_W / 2
        y_center = SLOT_Y + SLOT_H / 2
        return int(x_center), int(y_center)

    elif item_type == "stock":
        return STOCK_TAP_X, STOCK_TAP_Y

    return None


def card_color(suit):
    return "RED" if suit in ("H", "D") else "BLACK"


def apply_move_to_board(board, move):
    """
    Mirrors freecell_solver.apply_move, but mutates the CV-read `board` dict
    (lists of card dicts) instead of the solver's compact (rank, suit)
    tuples. This keeps `board` in sync with the physical game after we
    execute a move without paying for a fresh screenshot + CV read, so a
    whole batch of moves can be run per screen-read cycle instead of one.

    "draw" and "redeal" reveal/rearrange real physical cards this local
    model has no way to know ahead of a fresh screen read - the main loop
    breaks the batch immediately after executing either (see main()), so
    this function is never asked to simulate their effect.
    """
    kind = move[0]

    def record_foundation(card):
        rank, suit = card
        slot_idx = find_foundation_slot(board, suit)
        if slot_idx is not None:
            board["foundation"][slot_idx] = {
                "rank": rank, "suit": suit, "color": card_color(suit), "score": 1.0,
            }

    if kind == "col_to_found":
        _, ci, card = move
        board[f"col{ci}"].pop()
        record_foundation(card)
    elif kind == "waste_to_found":
        _, card = move
        board["waste"].pop()
        record_foundation(card)
    elif kind == "col_to_col":
        _, ci, cj, card, run_length = move
        moved = board[f"col{ci}"][-run_length:]
        del board[f"col{ci}"][-run_length:]
        board[f"col{cj}"].extend(moved)
    elif kind == "waste_to_col":
        _, cj, card = move
        board["waste"].pop()
        board[f"col{cj}"].append({"rank": card[0], "suit": card[1], "color": card_color(card[1]), "score": 1.0})
    elif kind == "found_to_col":
        _, card, cj = move
        slot_idx = find_foundation_slot(board, card[1])
        if slot_idx is not None:
            board["foundation"][slot_idx] = foundation_card_below(card)
        board[f"col{cj}"].append({"rank": card[0], "suit": card[1], "color": card_color(card[1]), "score": 1.0})


# Auto-complete endgame (race solver): with every card face up, the bot plays
# the stock/waste out instead of docking cards. If that stalls for this many
# cycles it docks again, well before the --max-stuck-cycles stop (15).
ENDGAME_DOCK_AFTER_CYCLES = 8

# Waste fan geometry, measured from live reads (Galaxy A21, 720x1600): the
# three fanned slots sit at these left edges (+/- 5 px between frames).
from game_profiles import P as _GAME
WASTE_FAN_X = tuple(_GAME["waste_fan_x"])
# Pause after a mid-batch stock tap so the draw animation lands before the
# next gesture touches the waste. Far shorter than a full capture cycle.
MID_BATCH_DRAW_SETTLE_SECONDS = 0.22


def next_fan_count(fan_count, move, after):
    """How many waste cards are fanned (visible) after `move`.

    `after` is the solver State once the move is applied. A draw fans the
    cards it turned up; a waste play makes the game re-fan the last
    min(3, waste size) cards.
    """
    kind = move[0]
    if kind == "draw":
        return min(3, len(after.waste))  if after.waste else 0
    if kind == "redeal":
        return 0
    if kind in ("waste_to_found", "waste_to_col"):
        # The game re-fans after every waste play: it always shows the last
        # min(3, waste size) cards, pulling older cards back into view, so
        # the playable card returns to the rightmost fan slot. (Live,
        # 2026-12-06: assuming the fan just shrank made the bot tap a third
        # chained waste card at x=475 where it no longer was; the next read
        # showed it re-fanned at the right-hand slot.)
        return min(3, len(after.waste))
    return fan_count


def waste_fan_from_state(after, fan_count):
    """Board-model waste dicts for the top `fan_count` cards of after.waste.

    Unknown identities stay "?" so execute_move's waste check refuses to
    swipe a card the bot has not actually confirmed.
    """
    fan = list(after.waste[-fan_count:]) if fan_count else []
    out = []
    for i, card in enumerate(fan):
        if card == UNKNOWN:
            out.append({"rank": "?", "suit": "?", "color": "?", "score": 0.0, "x": WASTE_FAN_X[i]})
        else:
            out.append({"rank": card[0], "suit": card[1], "color": card_color(card[1]),
                        "score": 1.0, "x": WASTE_FAN_X[i]})
    return out


def foundation_card_below(card):
    """Board-model dict for what a foundation shows once `card` leaves it."""
    rv = rank_val(card[0]) - 1
    if rv < 0:
        return None
    return {"rank": RANK_ORDER[rv], "suit": card[1], "color": card_color(card[1]),
            "score": 1.0, "reliable": True}


# ==============================================================================
# 3. MOVE TRANSLATION TO PHYSICAL GESTURES
# ==============================================================================
def scaled_swipe_ms(x1, y1, x2, y2, min_ms, max_ms):
    """Scale competitive swipe duration by drag distance."""
    dist = math.hypot(x2 - x1, y2 - y1)
    t = max(0.0, min(1.0, (dist - 100.0) / 480.0))
    return int(round(min_ms + (max_ms - min_ms) * t))


def execute_move(board, move, sim_mode=False, event_logger=None,
                 swipe_duration_ms=None, swipe_jitter=None, scale_swipe=False):
    """
    Translates a solver move into coordinates and triggers the swipe/tap.
    """
    kind = move[0]
    card = None
    emit = event_logger or (lambda event_name, **data: None)
    start_coords = None
    end_coords = None

    if kind == "col_to_found":
        _, ci, card = move
        start_coords = get_element_coords(board, "col", ci)
        end_coords = get_element_coords(board, "found", card[1])

    elif kind == "waste_to_found":
        _, card = move
        start_coords = get_element_coords(board, "waste", None)
        end_coords = get_element_coords(board, "found", card[1])

    elif kind == "col_to_col":
        _, ci, cj, card, run_length = move
        start_coords = get_element_coords(board, "col", ci, depth_from_bottom=run_length - 1)
        end_coords = get_element_coords(board, "col", cj)

    elif kind == "waste_to_col":
        _, cj, card = move
        start_coords = get_element_coords(board, "waste", None)
        end_coords = get_element_coords(board, "col", cj)

    elif kind == "found_to_col":
        _, card, cj = move
        start_coords = get_element_coords(board, "found", card[1])
        end_coords = get_element_coords(board, "col", cj)

    elif kind in ("draw", "redeal"):
        # Same physical button either way - the game itself decides
        # whether the tap draws the next 3 cards or triggers the redeal.
        start_coords = end_coords = get_element_coords(board, "stock", None)

    # Sanity-check: for moves that pop the top of a tableau column or the
    # top of waste, make sure the physical top card actually matches what
    # the solver believes is there. Board state and solver state can
    # diverge (e.g. a revealed card whose suit couldn't be read gets
    # dropped from the solver's view), and blindly swiping in that case
    # would drag the wrong real card.
    if kind in ("col_to_found", "col_to_col"):
        ci = move[1]
        run_length = move[4] if kind == "col_to_col" else 1
        physical_col = board[f"col{ci}"]
        top = physical_col[-run_length] if len(physical_col) >= run_length else None
        if not top or top.get("rank") != card[0] or top.get("suit") != card[1]:
            print(f"[Warn] Skipping move {move}: physical top of col{ci} "
                  f"({top}) does not match solver's expected card {card}. "
                  f"Board read is stale or ambiguous; will re-read next cycle.")
            emit(
                "move_rejected",
                move=move,
                reason="physical_top_mismatch",
                physical_top=top,
                expected_card=card,
            )
            return False
    elif kind == "found_to_col":
        # The foundation pile for this suit must visibly show exactly this
        # card; dragging from the wrong pile (or an empty box) would be worse
        # than doing nothing.
        slot_idx = find_foundation_slot(board, card[1])
        top = board["foundation"][slot_idx] if slot_idx is not None else None
        if not top or top.get("rank") != card[0] or top.get("suit") != card[1]:
            print(f"[Warn] Skipping move {move}: foundation for {card[1]} "
                  f"shows ({top}), not {card}; will re-read next cycle.")
            emit(
                "move_rejected",
                move=move,
                reason="foundation_top_mismatch",
                physical_top=top,
                expected_card=card,
            )
            return False
    elif kind in ("waste_to_found", "waste_to_col"):
        top = board["waste"][-1] if board["waste"] else None
        if not top or top.get("rank") != card[0] or top.get("suit") != card[1]:
            print(f"[Warn] Skipping move {move}: physical top of waste "
                  f"({top}) does not match solver's expected card {card}. "
                  f"Board read is stale or ambiguous; will re-read next cycle.")
            emit(
                "move_rejected",
                move=move,
                reason="physical_top_mismatch",
                physical_top=top,
                expected_card=card,
            )
            return False

    # Validate the destination against the current board model as well. A
    # tableau card can be read correctly at the source while the destination
    # rank/color is misread; the move generator then proposes a legal move for
    # the wrong board. Fail closed before swiping if the visible target cannot
    # accept this card (or if its read is ambiguous).
    if kind in ("col_to_col", "waste_to_col", "found_to_col"):
        cj = move[2] if kind in ("col_to_col", "found_to_col") else move[1]
        destination = board.get(f"col{cj}", [])
        target = destination[-1] if destination else None
        card_color_value = card_color(card[1])
        target_color = target.get("color") if target else None
        target_rank = target.get("rank") if target else None
        legal_drop = (
            card[0] == "K" if target is None else
            target_rank in ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
            and target_color in ("RED", "BLACK")
            and target.get("suit") in ("S", "H", "D", "C")
            and target_color == card_color(target["suit"])
            and card_color_value != target_color
            and rank_val(card[0]) == rank_val(target_rank) - 1
        )
        if not legal_drop:
            print(f"[Warn] Skipping move {move}: destination col{cj} top "
                  f"({target}) does not confirm a legal tableau drop; "
                  "will re-read next cycle.")
            emit(
                "move_rejected",
                move=move,
                reason="tableau_destination_mismatch",
                destination_top=target,
                expected_card=card,
            )
            return False

    if start_coords and end_coords:
        x1, y1 = start_coords
        x2, y2 = end_coords
        if kind in ("col_to_found", "waste_to_found", "draw", "redeal"):
            label = card if card is not None else kind
            print(f"[*] Action: Tap ({kind}): {label} at ({x1}, {y1})")
            emit(
                "gesture_planned",
                move=move,
                gesture="tap",
                start={"x": x1, "y": y1},
                simulation=sim_mode,
            )
            if sim_mode:
                print(f"   [Simulation] Would tap: bridge.tap({x1}, {y1})")
            else:
                bridge.tap(x1, y1)
        else:
            if (swipe_duration_ms is None and scale_swipe
                    and _GAME.get("swipe_ms_min") is not None
                    and _GAME.get("swipe_ms_max") is not None):
                swipe_duration_ms = scaled_swipe_ms(
                    x1, y1, x2, y2,
                    _GAME["swipe_ms_min"], _GAME["swipe_ms_max"],
                )
            run_note = f" (+{move[4] - 1} card(s) under it)" if kind == "col_to_col" and move[4] > 1 else ""
            print(
                f"[*] Action: Move {kind.replace('_', ' ')}: {card}{run_note} "
                f"from ({x1}, {y1}) to ({x2}, {y2})"
            )
            emit(
                "gesture_planned",
                move=move,
                gesture="swipe",
                start={"x": x1, "y": y1},
                end={"x": x2, "y": y2},
                duration_ms=swipe_duration_ms,
                jitter=swipe_jitter,
                simulation=sim_mode,
            )
            if sim_mode:
                print(f"   [Simulation] Would swipe: bridge.swipe({x1}, {y1}, {x2}, {y2})")
            else:
                bridge.swipe(
                    x1, y1, x2, y2,
                    duration_ms=swipe_duration_ms,
                    jitter=swipe_jitter,
                )
        emit("gesture_dispatched", move=move, simulation=sim_mode)
        return True
    else:
        print(f"[Error] Failed to resolve coordinates for move: {move}")
        emit("move_rejected", move=move, reason="coordinate_resolution_failed")
        return False

# ==============================================================================
# 4. MAIN LOOP
# ==============================================================================
# How long a history-contradicting foundation value must persist before we
# believe it over the history. Two quick sightings are NOT independent
# evidence - the unreliable-frame retry path re-reads just 1.5s apart, so an
# animation overlay lasting ~3s would "confirm" itself under a count-based
# rule. Real board changes persist indefinitely; overlays don't.
FOUNDATION_CONFIRM_SECONDS = 5.0


def reconcile_foundation_reads(board, accepted, pending, max_jump, emit, now, expected_cards=()):
    """Validate this frame's foundation reads against foundation physics.

    Score thresholds alone cannot separate animation garbage from genuine
    reads (corpus-measured: garbage scores up to 0.72, genuine reads as low
    as 0.32) - but physics can: within a run a foundation slot's suit never
    changes, its pile never shrinks, and it can only grow by as many cards
    as could have been played since the last read. Reads that violate this
    are rejected and the last accepted value is carried forward, so a
    transient popup can't corrupt the solver state OR flap the board
    signature the stuck-move detector depends on. A rejected value that
    keeps being read for FOUNDATION_CONFIRM_SECONDS is accepted anyway (a
    legitimate big jump, or the user started a new game) so a wrong
    rejection can't stick forever.

    accepted: slot_idx -> last trusted card dict, or None for observed-empty;
              a slot missing from the dict has never been observed, and its
              first reliable read is accepted as baseline.
    pending:  slot_idx -> [candidate, first_seen_monotonic] for reads
              awaiting persistence confirmation.
    Mutates board["foundation"] in place; returns a list of trust notes
    (empty when every slot was consistent).
    """
    notes = []
    slots = board.get("foundation", [])
    for i, card in enumerate(slots):
        if card is not None and not card.get("reliable", False):
            # Untrusted read (obscured/ambiguous crop): substitute the last
            # accepted value; don't touch pending - unreliable frames are
            # transient and shouldn't break a confirmation streak.
            prev = accepted.get(i)
            slots[i] = dict(prev, carried=True) if prev else None
            if prev:
                emit("foundation_read_carried", slot=i, untrusted=card, using=prev)
            else:
                notes.append(f"foundation slot {i}: untrusted read {card!r} with no history")
                emit("foundation_read_untrusted_no_history", slot=i, untrusted=card)
            continue

        read_key = (card["suit"], rank_val(card["rank"])) if card else None
        if i not in accepted:
            accepted[i] = None

        prev = accepted[i]
        prev_rv = rank_val(prev["rank"]) if prev else -1
        if read_key is None:
            compatible = prev is None  # an established pile never empties mid-run
        else:
            suit, rv = read_key
            same_suit = prev is None or prev["suit"] == suit
            compatible = same_suit and 0 <= rv - prev_rv <= max_jump

        corroborated = card is not None and (card["rank"], card["suit"]) in expected_cards
        if compatible and prev is None and card is not None and not corroborated:
            entry = pending.get(i)
            if not entry or entry[0] != read_key:
                pending[i] = [read_key, now]
                slots[i] = None
                notes.append(f"foundation slot {i}: confirming new pile {read_key}")
                emit("foundation_baseline_pending", slot=i, value=read_key)
                continue
            # Two distinct captures, with a minimum interval, establish a
            # new suit instead of locking in a single landing-animation read.
            if now - entry[1] < .15:
                slots[i] = None
                notes.append(f"foundation slot {i}: confirming new pile {read_key}")
                continue

        if compatible:
            accepted[i] = dict(card) if card else None
            pending.pop(i, None)
            continue

        entry = pending.get(i)
        if entry and entry[0] == read_key:
            if now - entry[1] >= FOUNDATION_CONFIRM_SECONDS:
                accepted[i] = dict(card) if card else None
                pending.pop(i, None)
                emit("foundation_read_accepted_after_persistence", slot=i, value=read_key)
                continue
        else:
            pending[i] = [read_key, now]

        slots[i] = dict(prev, carried=True) if prev else None
        prev_key = (prev["suit"], rank_val(prev["rank"])) if prev else None
        notes.append(
            f"foundation slot {i}: read {read_key} contradicts history "
            f"{prev_key}; keeping last known value"
        )
        emit("foundation_read_rejected", slot=i, rejected=read_key, keeping=prev_key)
    return notes


def record_pulldown_in_history(board, accepted, pending, card):
    """Tell the foundation tracker a pile legitimately shrank by one card.

    reconcile_foundation_reads() treats a shrinking pile as an impossible
    read (piles never shrink in normal play), so without this the next
    frames after a pull-down would be rejected and the bot would keep
    believing the pulled card was still banked. Call it after a
    found_to_col gesture succeeds, before apply_move_to_board().
    Returns the slot index updated, or None.
    """
    slot_idx = find_foundation_slot(board, card[1])
    if slot_idx is None:
        return None
    below = foundation_card_below(card)
    accepted[slot_idx] = dict(below) if below else None
    pending.pop(slot_idx, None)
    return slot_idx


def count_unresolved_cards(board):
    unresolved = 0
    for idx in range(7):
        for card in board.get(f"col{idx}", []):
            if card and (card.get("rank") == "?" or card.get("color") == "?"):
                unresolved += 1
    for area in ("waste", "foundation"):
        for card in board.get(area, []):
            if card and (card.get("rank") == "?" or card.get("color") == "?"):
                unresolved += 1
    return unresolved


def _images_differ(img_a, img_b, threshold=0.002):
    """True when two PIL images differ meaningfully beyond minor clock jitter."""
    if img_a is None or img_b is None:
        return False
    if img_a.size != img_b.size:
        return True
    arr_a = np.asarray(img_a.convert("RGB"))[::4, ::4].astype(np.int16)
    arr_b = np.asarray(img_b.convert("RGB"))[::4, ::4].astype(np.int16)
    changed = np.max(np.abs(arr_a - arr_b), axis=2) > 24
    return float(changed.mean()) > threshold


def save_stop_screens(img, capture_worker, frame_sequence, logs_dir=Path("logs")):
    """Save the end-of-round screen and, if it transitions, the score breakdown."""
    if img is None:
        return None, None
    stop_shot = Path(logs_dir) / datetime.now().strftime("results_%Y%m%d_%H%M%S.png")
    try:
        stop_shot.parent.mkdir(parents=True, exist_ok=True)
        img.save(stop_shot)
        print(f"[*] Saved the final screen to {stop_shot}")
    except Exception as exc:
        print(f"[Warn] Could not save the final screen: {exc}")
        return None, None

    # The score breakdown appears a few seconds after the "Well Done!" banner;
    # save it only when a newer, fresh frame actually differs from stop_shot.
    breakdown_shot = None
    if capture_worker is not None:
        time.sleep(4.0)
        latest = capture_worker.buffer.latest
        if (latest is not None and latest.image is not None
                and latest.sequence > frame_sequence
                and time.monotonic() - latest.completed <= 5.0
                and _images_differ(img, latest.image)):
            breakdown_shot = stop_shot.with_name(stop_shot.stem + "_breakdown.png")
            try:
                latest.image.save(breakdown_shot)
                print(f"[*] Saved the score screen to {breakdown_shot}")
            except Exception as exc:
                breakdown_shot = None
                print(f"[Warn] Could not save the score screen: {exc}")
    return stop_shot, breakdown_shot


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Automated Solitaire Stash Bot")
    parser.add_argument(
        "--sim",
        type=str,
        help="Run in simulation/dry-run mode on a static screenshot file path instead of a live device."
    )
    parser.add_argument(
        "--moves-per-cycle",
        type=int,
        default=12,
        help="Max solved moves to execute before re-capturing the screen and re-solving "
             "(0 = execute the entire computed path in one go). Between moves in a batch "
             "we update our local board model instead of re-reading the screen, so higher "
             "values are faster but rely on the physical game matching our model exactly; "
             "lower values re-verify against a fresh screenshot more often. Default: 12.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Seconds to wait after a batch of moves for the UI to settle before the next "
             "screen capture. Default: 0. "
             "Consecutive captures must also agree before card reading.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use the calibrated competitive profile (currently also the default): "
             "zero interval, exact coordinates, and fixed 200ms drags.",
    )
    parser.add_argument(
        "--minicap",
        action="store_true",
        help="Capture frames from a continuous minicap stream (30-60fps while "
             "the screen animates) instead of per-call screencap. Falls back to "
             "screencap automatically if the stream can't start or has no frame.",
    )
    parser.add_argument(
        "--minicap-serial",
        default=None,
        help="adb serial to attach minicap to (default: the current adb device).",
    )
    parser.add_argument(
        "--human",
        action="store_true",
        help="Restore human-like coordinate jitter, 720-860ms drags, and a "
             "0.9-1.5s randomized pause after every gesture. Much slower; use "
             "only when mimicking a human cadence matters more than speed.",
    )
    parser.add_argument(
        "--no-waste-counting",
        action="store_true",
        help="Do not identify half-hidden waste cards by card counting "
             "(treat them as unknown, the pre-2026-12-06 behaviour).",
    )
    parser.add_argument(
        "--no-foundation-pulldown",
        action="store_true",
        help="Race solver: never pull a card back off a foundation onto the "
             "tableau. By default the race solver may do so as a last resort, "
             "at most once per card per run, and only when the pulled card "
             "immediately takes the waste card or a revealing column run.",
    )
    parser.add_argument(
        "--max-stuck-cycles",
        type=int,
        default=15,
        help="Stop after this many consecutive reliable cycles with no board "
             "progress (no card banked and no face-down card revealed). The "
             "timed round does not auto-end, so without this a stuck endgame "
             "spins forever redealing the stock. 0 disables. Default: 15.",
    )
    parser.add_argument(
        "--debug-draws",
        action="store_true",
        help="When race mode chooses to draw while the board has an open "
             "stacking target, save the exact frame the reader worked from to "
             "logs/debug_draws/. Catches waste-card misreads (a playable card "
             f"the reader missed) in the act. Capped at {DEBUG_DRAW_LIMIT} frames.",
    )
    parser.add_argument(
        "--swipe-ms",
        type=int,
        default=None,
        help="Fixed swipe duration in milliseconds for the competitive profile. "
             "Default: 200, verified live with exact coordinates.",
    )
    parser.add_argument(
        "--calibrate-swipes",
        action="store_true",
        help="Run one move per read, disable swipe-coordinate jitter, and "
             "measure exact swipe durations. A failed swipe is retried on "
             "the unchanged board at the next duration.",
    )
    parser.add_argument(
        "--calibration-durations",
        default="450,550,650,750",
        help="Comma-separated swipe durations in milliseconds for "
             "--calibrate-swipes. Default: 450,550,650,750.",
    )
    parser.add_argument(
        "--no-fast-touch",
        dest="fast_touch",
        action="store_false",
        help="Start Android's `input` tool for every tap/swipe instead of the "
             "default persistent scrcpy control server (which injects ~55 ms "
             "sooner on the A21 and falls back to `input` if it fails).",
    )
    parser.add_argument("--fast-touch", dest="fast_touch", action="store_true",
                        help=argparse.SUPPRESS)  # the default; kept for old commands
    parser.add_argument(
        "--gesture-delay",
        type=float,
        default=None,
        help="Settle pause in seconds after each tap/swipe. Default: 0.12. "
             "Lower only if re-verified live.",
    )
    parser.add_argument(
        "--solver",
        choices=["search", "monte-carlo", "race"],
        default="race",
        help="Choose the move-selection engine. 'race' is the timed-round "
             "policy: instant greedy selection (no search budget), strict "
             "foundation > reveal > empty-column priority, refuses moves that "
             "neither reveal nor found (the in-place shuffle), and plays "
             "several moves per screen read. Use it when a countdown is "
             "running - see race_policy.py. Default: race."
    )
    parser.add_argument(
        "--solver-time-limit", type=float, default=0.5,
        help="Total search/Monte Carlo decision budget per cycle, in seconds. "
             "Default: 0.5. Race mode uses its bounded lookahead instead.",
    )
    parser.add_argument(
        "--save-screenshots", action="store_true",
        help="Save each live capture to live_screen.png for diagnostics. "
             "--debug-draws also enables saving; ordinary live reads stay in memory.",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        help="Write structured Solvitaire events as JSONL to this file."
    )
    parser.add_argument(
        "--logcat",
        action="store_true",
        help="Capture Android logcat in the background for this session."
    )
    parser.add_argument(
        "--logcat-file",
        type=str,
        help="Raw logcat output file. Default: logs/logcat_<timestamp>.log."
    )
    parser.add_argument(
        "--logcat-package",
        type=str,
        help="Android package to restrict logcat by process ID, when the app is running."
    )
    parser.add_argument(
        "--logcat-filter",
        action="append",
        default=[],
        help="Regex for logcat lines to keep. Repeat the option to add more filters."
    )
    parser.add_argument(
        "--clear-logcat",
        action="store_true",
        help="Clear the Android log buffer before capture starts."
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.solver_time_limit) or args.solver_time_limit <= 0:
        parser.error("--solver-time-limit must be a finite positive number")
    if args.swipe_ms is not None and args.swipe_ms <= 0:
        parser.error("--swipe-ms must be positive")
    try:
        args.calibration_durations = tuple(
            int(value.strip()) for value in args.calibration_durations.split(",")
            if value.strip()
        )
    except ValueError:
        parser.error("--calibration-durations must be comma-separated integers")
    if not args.calibration_durations or any(value <= 0 for value in args.calibration_durations):
        parser.error("--calibration-durations must contain positive integers")
    return args


def main():
    args = parse_args()

    if args.calibrate_swipes:
        # A fresh read after every move is what makes the result attributable
        # to one exact swipe. Random coordinate jitter is disabled at dispatch.
        args.moves_per_cycle = 1
        args.solver = "race"
        args.interval = 0.0

    if args.interval is None:
        args.interval = 0.0
    if args.minicap:
        try:
            bridge.enable_minicap(serial=args.minicap_serial)
        except Exception as e:
            print(f"[Warn] minicap stream unavailable ({e}); using screencap.",
                  file=sys.stderr)
    if args.fast_touch and args.sim is None and bridge.RUN_MODE in ("PC_ADB", "LOCAL_LADB"):
        try:
            bridge.enable_fast_touch()
        except Exception as e:
            print(f"[Warn] fast touch unavailable ({e}); using `input`.",
                  file=sys.stderr)
    if args.human:
        # Opt back into the old slow, randomized profile.
        bridge.configure_timing(human_mode=True, human_pacing=True)
        bridge.SWIPE_MS_MIN, bridge.SWIPE_MS_MAX = 720, 860
    if args.swipe_ms is not None:
        bridge.configure_timing(swipe_ms=args.swipe_ms)
    if args.gesture_delay is not None:
        bridge.configure_timing(
            post_tap=args.gesture_delay, post_swipe=args.gesture_delay,
        )

    sim_mode = args.sim is not None
    screenshot_file = args.sim if sim_mode else "live_screen.png"

    # Enabling logcat also enables a structured session log unless the user
    # already supplied an explicit JSONL path.
    if args.no_waste_counting:
        import solver_state
        solver_state.COUNT_COVERED_WASTE = False
    session_log_path = Path(args.log_file) if args.log_file else None
    if args.calibrate_swipes and session_log_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_log_path = Path("logs") / f"swipe_calibration_{stamp}.jsonl"
    if args.logcat and session_log_path is None:
        session_log_path = default_session_log_path()

    session_logger = SessionLogger(session_log_path) if session_log_path else None

    last_input_finished = 0.0

    def log_event(event_name, **data):
        nonlocal last_input_finished
        if event_name == "gesture_dispatched" and not sim_mode:
            last_input_finished = time.monotonic()
        if session_logger is not None:
            session_logger.event(event_name, **data)

    logcat_monitor = None
    logcat_path = None
    if args.logcat:
        logcat_path = Path(args.logcat_file) if args.logcat_file else default_logcat_path()
        logcat_monitor = LogcatMonitor(
            output_path=logcat_path,
            run_mode=bridge.RUN_MODE,
            package=args.logcat_package,
            include_patterns=args.logcat_filter,
            clear_first=args.clear_logcat,
        )

    if sim_mode:
        print(f"[*] Running in SIMULATION mode on file: {screenshot_file}")
        if not os.path.exists(screenshot_file):
            print(f"[Error] Simulation file '{screenshot_file}' does not exist.", file=sys.stderr)
            if session_logger is not None:
                session_logger.close()
            sys.exit(1)
    else:
        print(f"[*] Running in LIVE device mode (RUN_MODE: {bridge.RUN_MODE})")

    cycle_number = 0
    interrupted = False
    logcat_started = False
    previous_solver_signature = None
    previous_first_move = None
    excluded_first_moves = set()
    calibration_duration_index = 0
    calibration_retry_move = None
    previous_calibration_attempt = None
    calibration_results = []
    if args.calibrate_swipes:
        print("[*] SWIPE CALIBRATION mode: one move per read, exact coordinates, "
              f"durations={args.calibration_durations}ms")
    # A move that fails once might just be a one-off flaky gesture, worth
    # retrying later - but a move that keeps failing repeatedly from the
    # SAME board state (some specific source/destination pairing the
    # device consistently rejects at that column depth/coordinates) will
    # otherwise get proposed again every time some unrelated move
    # elsewhere succeeds and clears the one-retry exclusion above, wasting
    # most of the run stuck on it. Keyed on (board signature, move), not
    # just the move alone: the same move tuple can mean a completely
    # different physical drag once column heights/hidden-card counts
    # change, so a failure at one layout must not blacklist it forever at
    # every future layout too. Only meaningful when each cycle executes
    # and verifies exactly one move - with a multi-move batch (the
    # default), a failure can only be pinned on "something in the batch
    # didn't happen ", not specifically on its first move.
    MOVE_PERMANENT_EXCLUDE_THRESHOLD = 3
    track_move_failures = args.moves_per_cycle == 1
    move_failure_counts = {}
    permanently_excluded_by_state = set()
    # Real board states from the last several cycles - not just the
    # immediately previous one. Two occupied columns can score identically
    # under the heuristic (e.g. a red Queen sitting on either of two black
    # Kings), so the search can end up "preferring" to shuffle a card
    # back and forth between them across cycles: each individual move
    # genuinely succeeds (so the single-previous-cycle stuck-move check
    # above never fires), but it just walks the board back to a state
    # already visited a few cycles ago instead of making progress.
    recent_board_signatures = deque(maxlen=10)
    # Temporal foundation tracking (see reconcile_foundation_reads): the
    # jump cap is how many foundation plays could legitimately happen since
    # the previous read - the *_to_found moves actually executed last cycle
    # plus a couple of game-side auto-completes. Deriving it from executed
    # moves (rather than the --moves-per-cycle setting) keeps the physics
    # filter tight even with batch 0, where a whole winning path can run in
    # one cycle.
    foundation_accepted = {}
    foundation_pending = {}
    # Cards pulled back off a foundation this run (race solver). Each card
    # may be pulled at most once per run - the hard bound that stops the
    # pull-down move from ever cycling (see race_policy's pull-down notes).
    pulled_down_cards = set()
    auto_complete_frames = 0
    last_cycle_found_plays = 0
    last_cycle_found_cards = []
    debug_draw_count = 0
    consecutive_unreliable_frames = 0
    consecutive_impossible_frames = 0
    # No-progress stop: this game's round doesn't auto-end (observed running
    # 7+ min), so a stuck endgame otherwise spins forever redealing the stock.
    # Track the best confirmed board progress seen (see the stall check in
    # the loop for the metric and the two-frame confirmation rule) and stop
    # after a stretch long enough to have cycled the whole stock with no
    # gain. 0 disables it (via --max-stuck-cycles).
    # Baseline must start below any real frame's value: the metric is
    # negative for the whole early game (a fresh deal reads about -21+28),
    # so a fixed low guess would risk out-ranking real frames and counting
    # genuine progress as "stuck" - the first confirmed frame sets it.
    best_progress = float("-inf")
    prev_progress = None
    cycles_without_progress = 0
    previous_issue_signature = None
    nongameplay_frames = 0
    nongameplay_reason = None
    last_nongameplay_img = None
    # A post-game screen often keeps animating, so no settled frame ever
    # arrives and each wait times out (4s). Live 2026-10-10 one session sat
    # through 68 such timeouts (~4.5 min) after the round ended.
    capture_failures_after_nongameplay = 0
    capture_worker = None
    frame_sequence = 0
    stock_history = StockHistory(STOCK_TOTAL)

    try:
        if not sim_mode:
            capture_source = (
                VideoScreenrecordCapture(
                    bridge._adb_prefix(),
                    pipeline_margin=_GAME.get("capture_pipeline_margin"),
                )
                if bridge.RUN_MODE in ("PC_ADB", "LOCAL_LADB")
                else bridge.screenshot
            )
            capture_worker = BackgroundCapture(
                capture_source,
                tolerance=_GAME.get("capture_tolerance", 0.0005),
                popup_delay_s=_GAME.get("capture_popup_delay_s"),
                popup_tolerance=_GAME.get("capture_popup_tolerance", 0.0),
                popup_max_box=_GAME.get("capture_popup_max_box"),
                sparkle_bounds=_GAME.get("capture_sparkle_bounds"),
            ).start()
        if logcat_monitor is not None:
            if logcat_monitor.start():
                logcat_started = True
                pid_text = ", ".join(logcat_monitor.resolved_pids) or "all processes"
                print(f"[*] Logcat capture started: {logcat_path} ({pid_text})")
                log_event(
                    "logcat_started",
                    path=logcat_path,
                    package=args.logcat_package,
                    pids=logcat_monitor.resolved_pids,
                    filters=args.logcat_filter,
                )
            else:
                print(f"[Warn] Logcat capture could not start: {logcat_monitor.error}")
                log_event("logcat_start_failed", error=logcat_monitor.error)

        log_event(
            "session_started",
            mode="simulation" if sim_mode else "live",
            solver=args.solver,
            screenshot=screenshot_file,
            run_mode=bridge.RUN_MODE,
            moves_per_cycle=args.moves_per_cycle,
            interval_seconds=args.interval,
            solver_time_limit=args.solver_time_limit,
            started_local=datetime.now().isoformat(),
        )

        while True:
            cycle_number += 1
            cycle_started = time.perf_counter()
            log_event("cycle_started", cycle=cycle_number)

            if not sim_mode:
                print("[*] Waiting for a fresh settled frame...")
                capture_started = time.perf_counter()
                frame = capture_worker.buffer.wait(
                    not_before=last_input_finished, after_sequence=frame_sequence,
                )
                img = frame.image if frame is not None else None
                capture_seconds = time.perf_counter() - capture_started
                log_event("frame_settle_check", cycle=cycle_number,
                          sequence=frame.sequence if frame else None,
                          motion_fraction=frame.motion if frame else None,
                          settled=img is not None,
                          wait_seconds=capture_seconds,
                          frame_age_seconds=time.monotonic()-frame.started if frame else None,
                          # [seconds after last input, motion, changed bbox]
                          # for each unsettled frame: shows what delayed it.
                          motion_trace=capture_worker.buffer.trace_since(last_input_finished)
                          if last_input_finished else None)

                if img:
                    frame_sequence = frame.sequence
                    if args.save_screenshots or args.debug_draws:
                        # Read in memory; write a PNG only for diagnostics.
                        img.save(screenshot_file, compress_level=1)
                    log_event(
                        "screenshot_captured",
                        cycle=cycle_number,
                        path=screenshot_file if (args.save_screenshots or args.debug_draws) else None,
                        duration_seconds=capture_seconds,
                    )
                else:
                    print("[Warn] Capture failed or board still moving; retrying without game inputs.")
                    log_event(
                        "screenshot_failed",
                        cycle=cycle_number,
                        duration_seconds=capture_seconds,
                    )
                    if nongameplay_frames:
                        capture_failures_after_nongameplay += 1
                        if capture_failures_after_nongameplay >= 2:
                            print(f"[*] Stopping: {nongameplay_reason} (screen still animating). "
                                  "No further game inputs sent.")
                            stop_shot, breakdown_shot = save_stop_screens(
                                last_nongameplay_img, capture_worker, frame_sequence,
                            )
                            log_event("session_screen_stop", reason=nongameplay_reason,
                                      capture_failures=capture_failures_after_nongameplay,
                                      screen=str(stop_shot) if stop_shot else None,
                                      breakdown=str(breakdown_shot) if breakdown_shot else None)
                            break
                    time.sleep(0.15)
                    continue
                capture_failures_after_nongameplay = 0

            if not sim_mode:
                frame_bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
                reason = gameplay_screen_reason(frame_bgr)
                if reason:
                    nongameplay_frames += 1
                    nongameplay_reason = reason
                    last_nongameplay_img = img
                    log_event("nongameplay_screen", cycle=cycle_number, reason=reason,
                              consecutive=nongameplay_frames)
                    if nongameplay_frames >= 3:
                        print(f"[*] Stopping: {reason}. No further game inputs sent.")
                        stop_shot, breakdown_shot = save_stop_screens(
                            img, capture_worker, frame_sequence,
                        )
                        log_event("session_screen_stop", reason=reason,
                                  screen=str(stop_shot) if stop_shot else None,
                                  breakdown=str(breakdown_shot) if breakdown_shot else None)
                        break
                    time.sleep(.15)
                    continue
                nongameplay_frames = 0
                last_nongameplay_img = None

            print("[*] Analyzing board state...")
            board_started = time.perf_counter()
            try:
                board = (read_board(screenshot_file) if sim_mode else
                         read_board_image(frame_bgr))
            except Exception as exc:
                board_seconds = time.perf_counter() - board_started
                print(f"[Error] Failed to read board: {exc}")
                log_event(
                    "board_read_failed",
                    cycle=cycle_number,
                    error=str(exc),
                    duration_seconds=board_seconds,
                )
                if sim_mode:
                    break
                time.sleep(3.0)
                continue

            board_seconds = time.perf_counter() - board_started
            unresolved_cards = count_unresolved_cards(board)
            log_event(
                "board_read",
                cycle=cycle_number,
                duration_seconds=board_seconds,
                unresolved_cards=unresolved_cards,
                board=board,
            )

            print("[*] Board Cards Detected:")
            for idx in range(7):
                col_key = f"col{idx}"
                col_info = [f"{c['rank']}({c['color']})" for c in board[col_key]]
                print(f"  col{idx}: {col_info}")

            waste_info = [f"{c['rank']}({c['color']})" for c in board["waste"]]
            found_info = [f"{c['rank']}({c['color']})" if c else "None" for c in board["foundation"]]
            print(f"  waste: {waste_info}")
            print(f"  foundation: {found_info}")

            assign_pseudo_suits(board)

            def emit_trust(event_name, **data):
                log_event(event_name, cycle=cycle_number, **data)

            trust_notes = reconcile_foundation_reads(
                board, foundation_accepted, foundation_pending,
                last_cycle_found_plays + 2, emit_trust, time.monotonic(),
                expected_cards=last_cycle_found_cards,
            )

            state = build_solver_state(board, stock_total=STOCK_TOTAL)
            state["issues"] = trust_notes + state["issues"]
            history_notes = stock_history.observe(state)
            for note in history_notes:
                log_event("stock_history", cycle=cycle_number, message=note)
            if state["previous_moves_dispatched"]:
                log_event(
                    "move_verification", cycle=cycle_number,
                    dispatched=state["previous_moves_dispatched"],
                    confirmed=state["previous_moves_confirmed"],
                )
            cols = state["cols"]
            waste = state["waste"]
            found = state["found"]
            stock_remaining = state["stock_remaining"]
            truncated_columns = state["truncated_columns"]
            issues = state["issues"]
            stock_cards = state["stock_cards"]
            for msg in issues:
                print(f"[Warn] {msg}")

            # A single 52-card deck can never over- or under-account for its
            # cards - stock_remaining outside [0, STOCK_TOTAL] means the CV
            # read itself is corrupted (e.g. a garbled screenshot right
            # after a device reconnect made detect_column_height()
            # hallucinate a column dozens of cards deep, or a whole
            # foundation pile was dropped from the read), not that the board
            # is in a strange but real state. Solving/executing against a
            # hallucinated board computes tap coordinates for cards that
            # don't exist at those positions - confirmed live: this silently
            # sent taps outside the tableau entirely and backed out of the
            # game. Treat it like a failed capture/read and retry. Lesser
            # trust problems (a truncated column, an unresolved waste card)
            # get a couple of quick re-reads - animations settle in about a
            # second - before proceeding best-effort so a persistent quirk
            # can't stall the loop forever.
            # A CHANGED issue set means a new problem, not the same stable
            # quirk - re-arm the retry budget so a fresh transient still
            # gets its re-reads even after a permanent oddity (e.g. a
            # stably ambiguous straddled crop) exhausted them.
            issue_signature = tuple(issues)
            if issues and issue_signature != previous_issue_signature:
                consecutive_unreliable_frames = 0
            previous_issue_signature = issue_signature

            raw_stock_remaining = state.get("raw_stock_remaining", stock_remaining)
            stock_impossible = bool(
                state.get("stock_impossible", stock_remaining < 0 or stock_remaining > STOCK_TOTAL)
            )
            consecutive_impossible_frames = \
                consecutive_impossible_frames + 1 if stock_impossible else 0
            if not sim_mode and (
                stock_impossible or (issues and consecutive_unreliable_frames < 2)
            ):
                consecutive_unreliable_frames += 1
                print(f"[Warn] Unreliable board read "
                      f"(stock_remaining={raw_stock_remaining}); "
                      f"discarding this cycle and re-reading.")
                log_event(
                    "board_read_unreliable",
                    cycle=cycle_number,
                    issues=issues,
                    stock_remaining=stock_remaining,
                    raw_stock_remaining=raw_stock_remaining,
                    stock_impossible=stock_impossible,
                    consecutive=consecutive_unreliable_frames,
                )
                # Impossible stock retries indefinitely by design (executing
                # against a hallucinated board physically backed out of the
                # game once), but after a while it's clearly not a transient
                # animation - a dialog or overlay needs a human - so back
                # off to spare the device and the log.
                if consecutive_impossible_frames > 5:
                    print("[Warn] Board has read as impossible for "
                          f"{consecutive_impossible_frames} consecutive reads; "
                          "an overlay or dialog may need attention.")
                    time.sleep(10.0)
                else:
                    time.sleep(0.3 if stock_impossible else 0.15)
                continue
            if not issues:
                # only a clean frame re-arms the retry budget - a stable
                # board quirk gets its two re-reads once, then proceeds
                # best-effort every cycle instead of paying the retry tax
                # forever (see the issue-signature re-arm above for new
                # problems)
                consecutive_unreliable_frames = 0
            last_cycle_found_plays = 0
            last_cycle_found_cards = []

            # No-progress stop condition. The metric counts exactly what is
            # monotone in a real game: cards banked (x100), cards permanently
            # out of the stock/waste cycle (tableau card count - a
            # waste->column play banks and reveals nothing, but it is real
            # progress: the card never returns to the cycle and the draw
            # offset shifts so later passes reach new cards), and face-down
            # cards revealed. Null tableau shuffles and bare draws/redeals
            # move none of these terms, so a stretch past the limit with no
            # term improving means the bot is cycling the stock with nothing
            # left to do - stop rather than spin until (or past) the clock.
            # An improvement only counts once it holds for two consecutive
            # frames (min of the last two reads): the documented CV failure
            # class is a single mid-animation frame reading too high (short
            # column, inflated foundation), and a one-frame spike must not
            # permanently raise a bar that genuine progress then can't clear.
            founded_count = sum(v + 1 for v in found.values())
            face_down = sum(1 for c in cols for card in c if card == UNKNOWN)
            tableau_cards = sum(len(c) for c in cols)
            # A pulled-down card was banked once; credit it so taking it back
            # down for a payoff move doesn't read as going backwards. The
            # credit only grows (once per card), so it can't hide a loop.
            progress = ((founded_count + len(pulled_down_cards)) * 100
                        + tableau_cards - face_down)
            confirmed = (progress if prev_progress is None
                         else min(progress, prev_progress))
            prev_progress = progress
            if confirmed > best_progress:
                best_progress = confirmed
                cycles_without_progress = 0
            else:
                cycles_without_progress += 1
            if (args.max_stuck_cycles > 0
                    and cycles_without_progress >= args.max_stuck_cycles):
                print(f"[*] No board progress for {cycles_without_progress} "
                      f"cycles ({founded_count} cards on foundations); the "
                      f"position looks stuck. Stopping.")
                log_event(
                    "stopped_no_progress",
                    cycle=cycle_number,
                    founded=founded_count,
                    cycles_without_progress=cycles_without_progress,
                    progress=progress,
                    best_progress=best_progress,
                )
                break

            print("[*] Formulated Solver State:")
            print(f"  Cols: {cols}")
            print(f"  Waste: {waste}")
            print(f"  Found: {found}")
            print(f"  Stock remaining: {stock_remaining}")
            log_event(
                "solver_state_built",
                cycle=cycle_number,
                columns=cols,
                waste=waste,
                foundations=found,
                stock_remaining=stock_remaining,
                truncated_columns=truncated_columns,
                issues=issues,
                stock_history_synced=state["stock_history_synced"],
                stock_cards=stock_cards,
            )

            # execute_move() only confirms a gesture was dispatched, not that
            # the physical game actually applied it - a swipe can be issued
            # cleanly and still not register on the device. Detect that by
            # comparing this fresh read against the read from before the
            # previous cycle's moves: if nothing changed despite having
            # attempted a real move, that move is a no-op on the real board
            # and re-suggesting it as-is would just repeat forever.
            current_solver_signature = (
                tuple(tuple(c) for c in cols), tuple(waste),
                tuple(sorted(found.items())), stock_remaining,
            )
            unchanged_attempt = (
                (args.solver == "search" or (args.solver == "race" and track_move_failures))
                and previous_first_move is not None
                and current_solver_signature == previous_solver_signature
            )
            calibration_retrying = False
            if previous_calibration_attempt is not None:
                succeeded = not unchanged_attempt
                result = {
                    **previous_calibration_attempt,
                    "success": succeeded,
                    "cycle_verified": cycle_number,
                }
                calibration_results.append(result)
                status = "PASS" if succeeded else "FAIL"
                print(f"[Calibration] {status}: {result['duration_ms']}ms "
                      f"for {result['move']}")
                log_event("swipe_calibration_result", **result)

                if succeeded:
                    calibration_duration_index = (
                        calibration_duration_index + 1
                    ) % len(args.calibration_durations)
                    calibration_retry_move = None
                elif calibration_duration_index + 1 < len(args.calibration_durations):
                    calibration_duration_index += 1
                    calibration_retry_move = previous_calibration_attempt["move"]
                    calibration_retrying = True
                    next_ms = args.calibration_durations[calibration_duration_index]
                    print(f"[Calibration] Board unchanged; retrying the same move "
                          f"at {next_ms}ms.")
                else:
                    calibration_duration_index = 0
                    calibration_retry_move = None
                    print("[Calibration] All durations failed for the same move; "
                          "treating this as an alignment/state failure, not a speed result.")
                previous_calibration_attempt = None

            if unchanged_attempt:
                if calibration_retrying:
                    # Keep the same move eligible so duration is the only
                    # changed variable on the next attempt.
                    excluded_first_moves = set()
                else:
                    print(f"[Warn] Board unchanged after attempting {previous_first_move}; "
                          f"excluding it and re-solving.")
                    log_event("move_stuck_excluding", cycle=cycle_number, move=previous_first_move)
                    excluded_first_moves.add(previous_first_move)

                if track_move_failures and not calibration_retrying:
                    failure_key = (previous_solver_signature, previous_first_move)
                    fail_count = move_failure_counts.get(failure_key, 0) + 1
                    move_failure_counts[failure_key] = fail_count
                    if fail_count >= MOVE_PERMANENT_EXCLUDE_THRESHOLD:
                        print(f"[Warn] {previous_first_move} has now failed {fail_count} times "
                              f"from this exact board state; excluding it for this state.")
                        log_event(
                            "move_permanently_excluding",
                            cycle=cycle_number,
                            move=previous_first_move,
                            fail_count=fail_count,
                        )
                        permanently_excluded_by_state.add(failure_key)
            else:
                excluded_first_moves = set()
                if track_move_failures and previous_first_move is not None:
                    # The move attempted from the previous state either
                    # succeeded or this is a fresh state either way - any
                    # accumulated failure count for that specific
                    # (state, move) pairing no longer reflects reality.
                    move_failure_counts.pop((previous_solver_signature, previous_first_move), None)
            previous_solver_signature = current_solver_signature
            previous_first_move = None
            recent_board_signatures.append(current_solver_signature)

            solved = False  # monte-carlo doesn't track full-game-solved status; only "search" sets this

            if args.solver == "race":
                # Timed round: pick instantly and play a batch per screen
                # read. No search budget - the clock is the scarce resource,
                # and with face-down cards the search couldn't plan past the
                # first one anyway (it reported "exhausted" every cycle).
                solver_started = time.perf_counter()
                state = State(cols, waste, stock_remaining, STOCK_TOTAL, found, stock=stock_cards)
                batch_cap = args.moves_per_cycle if args.moves_per_cycle > 0 else 8
                excluded_first_moves.update(
                    move for signature, move in permanently_excluded_by_state
                    if signature == current_solver_signature
                )
                if race_policy.auto_complete_ready(state):
                    auto_complete_frames += 1
                    print("[*] Every card is face up and the draw pile is played out; "
                          "the game auto-completes from here.")
                    log_event("auto_complete_ready", cycle=cycle_number,
                              consecutive=auto_complete_frames)
                    if auto_complete_frames >= 2:
                        print("[*] Confirmed on two reads. Stopping so the game can finish.")
                        break
                else:
                    auto_complete_frames = 0
                batch = race_policy.plan_batch(
                    state, max_moves=batch_cap, exclude=excluded_first_moves,
                    pulled_down=None if args.no_foundation_pulldown else pulled_down_cards,
                    # Leave docking to auto-complete unless that endgame has
                    # stalled; then bank cards before the clock runs out.
                    endgame=cycles_without_progress < ENDGAME_DOCK_AFTER_CYCLES,
                )
                if args.calibrate_swipes and calibration_retry_move is not None:
                    # The verified board is unchanged, so replay the identical
                    # legal move with only duration changed.
                    batch = [calibration_retry_move]
                    calibration_retry_move = None
                track_move_failures = len(batch) == 1
                solver_seconds = time.perf_counter() - solver_started

                # Debug capture: if the only thing we chose to do is draw while
                # the board has an open place to stack a card, a playable waste
                # card may have been misread (the "red 3 cycled over an open
                # black 4" case). Snapshot the exact frame the reader worked
                # from so the miss can be inspected pixel-for-pixel later. Cheap
                # (a file copy of the frame already on disk), bounded, live-only.
                if (args.debug_draws and not sim_mode and batch
                        and batch[0][0] in ("draw", "redeal")):
                    open_targets = [
                        c[-1] for c in cols
                        if c and c[-1] != UNKNOWN
                    ] + (["<empty column>"] if any(not c for c in cols) else [])
                    if open_targets and debug_draw_count < DEBUG_DRAW_LIMIT:
                        debug_draw_count += 1
                        dbg_dir = Path("logs/debug_draws")
                        dbg_dir.mkdir(parents=True, exist_ok=True)
                        dbg_path = dbg_dir / f"cycle_{cycle_number:04d}.png"
                        try:
                            img.save(dbg_path, compress_level=1)
                        except OSError as e:
                            print(f"[Warn] debug-draw capture failed: {e}")
                        else:
                            print(f"[Debug] Drawing with open targets {open_targets}; "
                                  f"saved frame -> {dbg_path}")
                            log_event(
                                "debug_draw_capture",
                                cycle=cycle_number,
                                frame=str(dbg_path),
                                waste=waste,
                                open_targets=open_targets,
                            )
                log_event(
                    "solver_finished",
                    cycle=cycle_number,
                    solver="race",
                    duration_seconds=solver_seconds,
                    path_length=len(batch),
                    path=batch,
                )
                if batch:
                    previous_first_move = batch[0]
                    print(f"[*] Race: executing {len(batch)} move(s) this cycle:")
                    # Mirror the plan on the solver state so the waste fan can
                    # be modelled through draws that stock history confirmed.
                    batch_sim = state
                    fan_count = len(board["waste"])
                    for idx, move in enumerate(batch):
                        print(f"  {idx + 1}. {move}")
                        is_swipe = move[0] in ("col_to_col", "waste_to_col", "found_to_col")
                        calibration_duration = (
                            args.calibration_durations[calibration_duration_index]
                            if args.calibrate_swipes and is_swipe else None
                        )
                        ok = execute_move(
                            board, move, sim_mode=sim_mode, event_logger=log_event,
                            swipe_duration_ms=calibration_duration,
                            swipe_jitter=False if calibration_duration is not None else None,
                            scale_swipe=(args.swipe_ms is None and not args.human and not args.calibrate_swipes),
                        )
                        if ok and calibration_duration is not None:
                            previous_calibration_attempt = {
                                "move": move,
                                "duration_ms": calibration_duration,
                                "cycle_attempted": cycle_number,
                            }
                        if ok:
                            stock_history.record_move(move)
                        if ok and move[0] in ("col_to_found", "waste_to_found"):
                            last_cycle_found_plays += 1
                            last_cycle_found_cards.append(move[2] if move[0] == "col_to_found" else move[1])
                        if move[0] == "found_to_col":
                            # Count the attempt whether or not the gesture
                            # was dispatched: a pull-down that keeps failing
                            # must not be retried every cycle either.
                            pulled_down_cards.add(move[1])
                            if ok:
                                slot = record_pulldown_in_history(
                                    board, foundation_accepted, foundation_pending, move[1],
                                )
                                log_event("foundation_pulldown", cycle=cycle_number,
                                          card=move[1], target_col=move[2], slot=slot)
                        log_event(
                            "move_result", cycle=cycle_number, batch_index=idx,
                            move=move, success=ok,
                        )
                        if not ok:
                            print("[*] Stopping batch early; re-reading next cycle.")
                            break
                        if idx == len(batch) - 1:
                            break
                        batch_sim = apply_move(batch_sim, move)
                        if move[0] in ("draw", "redeal"):
                            # Only reached when stock history confirmed what
                            # this draw turns up (race_policy.plan_batch).
                            if not sim_mode:
                                time.sleep(MID_BATCH_DRAW_SETTLE_SECONDS)
                        else:
                            apply_move_to_board(board, move)
                        if move[0] in ("draw", "redeal", "waste_to_found", "waste_to_col"):
                            fan_count = next_fan_count(fan_count, move, batch_sim)
                            board["waste"] = waste_fan_from_state(batch_sim, fan_count)
                else:
                    print("[*] Race: no productive move available (board stuck).")
                    log_event("no_move_selected", cycle=cycle_number, solver="race")
            elif args.solver == "monte-carlo":
                print("[*] Running Monte Carlo move search...")
                solver_started = time.perf_counter()
                state = State(cols, waste, stock_remaining, STOCK_TOTAL, found, stock=stock_cards)
                move, statistics = choose_move_monte_carlo(
                    state, time_limit=args.solver_time_limit,
                )
                solver_seconds = time.perf_counter() - solver_started
                print_statistics(statistics)

                stats_payload = [
                    {
                        "move": stats.move,
                        "visits": stats.visits,
                        "wins": stats.wins,
                        "win_rate": stats.win_rate,
                        "average_score": stats.average_score,
                    }
                    for stats in statistics
                ]
                log_event(
                    "solver_finished",
                    cycle=cycle_number,
                    solver="monte-carlo",
                    duration_seconds=solver_seconds,
                    selected_move=move,
                    statistics=stats_payload,
                    simulations_completed=sum(stats.visits for stats in statistics),
                )

                if move:
                    ok = execute_move(
                        board,
                        move,
                        sim_mode=sim_mode,
                        event_logger=log_event,
                        scale_swipe=(args.swipe_ms is None and not args.human),
                    )
                    if ok:
                        stock_history.record_move(move)
                    if ok and move[0] in ("col_to_found", "waste_to_found"):
                        last_cycle_found_plays += 1
                        last_cycle_found_cards.append(move[2] if move[0] == "col_to_found" else move[1])
                    log_event(
                        "move_result",
                        cycle=cycle_number,
                        move=move,
                        success=ok,
                    )
                else:
                    print("[*] No moves found. Board might already be solved or no path exists.")
                    log_event("no_move_selected", cycle=cycle_number, solver="monte-carlo")
            else:
                print("[*] Searching for a path...")
                solver_started = time.perf_counter()
                solver_deadline = time.monotonic() + args.solver_time_limit
                path, explored, status = [], 0, "timeout"
                cycle_guard_excluded = set()
                state_permanent_exclusions = {
                    move for (signature, move) in permanently_excluded_by_state
                    if signature == current_solver_signature
                }
                for _attempt in range(4):
                    remaining_budget = solver_deadline - time.monotonic()
                    if remaining_budget <= 0:
                        break
                    path, explored, solved, status = solve(
                        cols,
                        initial_waste=waste,
                        initial_stock_remaining=stock_remaining,
                        initial_stock_total=STOCK_TOTAL,
                        initial_found=found,
                        time_limit=remaining_budget,
                        initial_stock=stock_cards,
                        excluded_first_moves=(
                            excluded_first_moves | cycle_guard_excluded | state_permanent_exclusions
                        ),
                    )
                    if not path:
                        break
                    # Would committing this move just walk the board back into
                    # a state we've already visited in the last several
                    # cycles? Two occupied columns can score identically
                    # under the heuristic (e.g. a red Queen sitting on either
                    # of two black Kings), so the search can end up
                    # "preferring" to shuffle a card between them forever -
                    # each individual move genuinely succeeds (the
                    # single-previous-cycle stuck-move check above never
                    # fires), it just never goes anywhere.
                    start_state = State(cols, waste, stock_remaining, STOCK_TOTAL, found, stock=stock_cards)
                    next_state = apply_move(start_state, path[0])
                    next_signature = (
                        next_state.cols, next_state.waste,
                        next_state.found, next_state.stock_remaining,
                    )
                    if next_signature not in recent_board_signatures:
                        break
                    print(f"[Warn] {path[0]} would revisit a recently seen board "
                          f"state; excluding it and re-solving.")
                    log_event("move_cycle_excluding", cycle=cycle_number, move=path[0])
                    cycle_guard_excluded.add(path[0])

                    # This exclusion only lasts for the rest of *this*
                    # cycle's retry loop (cycle_guard_excluded is rebuilt
                    # fresh next cycle) - when the only two productive-
                    # looking moves are symmetric under the heuristic (e.g.
                    # a red 6 that stacks equally well on either of two
                    # black 7s), both get excluded here, attempts run out,
                    # Track repeat offenders the same way the
                    # stuck-move guard above does, so a move caught cycling
                    # from this exact state several times gets permanently
                    # excluded from it instead of oscillating forever.
                    cycle_failure_key = (current_solver_signature, path[0])
                    cycle_fail_count = move_failure_counts.get(cycle_failure_key, 0) + 1
                    move_failure_counts[cycle_failure_key] = cycle_fail_count
                    if cycle_fail_count >= MOVE_PERMANENT_EXCLUDE_THRESHOLD:
                        print(f"[Warn] {path[0]} has now been caught cycling "
                              f"{cycle_fail_count} times from this exact board "
                              f"state; excluding it for this state.")
                        log_event(
                            "move_permanently_excluding",
                            cycle=cycle_number,
                            move=path[0],
                            fail_count=cycle_fail_count,
                            reason="cycling",
                        )
                        permanently_excluded_by_state.add(cycle_failure_key)
                    path, solved, status = [], False, "cycle_excluded"
                else:
                    print("[Warn] No non-cycling move found within the decision budget.")
                solver_seconds = time.perf_counter() - solver_started
                log_event(
                    "solver_finished",
                    cycle=cycle_number,
                    solver="search",
                    duration_seconds=solver_seconds,
                    explored_states=explored,
                    solved=solved,
                    status=status,
                    path_length=len(path),
                    path=path,
                )

                if path:
                    batch = path if args.moves_per_cycle <= 0 else path[:args.moves_per_cycle]
                    previous_first_move = batch[0]
                    print(f"[*] Executing {len(batch)} move(s) this cycle:")
                    batch_completed = True
                    for idx, move in enumerate(batch):
                        print(f"  {idx + 1}. {move}")
                        ok = execute_move(
                            board,
                            move,
                            sim_mode=sim_mode,
                            event_logger=log_event,
                            scale_swipe=(args.swipe_ms is None and not args.human),
                        )
                        if ok:
                            stock_history.record_move(move)
                        if ok and move[0] in ("col_to_found", "waste_to_found"):
                            last_cycle_found_plays += 1
                            last_cycle_found_cards.append(move[2] if move[0] == "col_to_found" else move[1])
                        log_event(
                            "move_result",
                            cycle=cycle_number,
                            batch_index=idx,
                            move=move,
                            success=ok,
                        )
                        if not ok:
                            print("[*] Stopping batch early; will re-read the board next cycle.")
                            batch_completed = False
                            break
                        if move[0] in ("draw", "redeal"):
                            # Reveals/rearranges real physical cards this
                            # local model can't simulate (see
                            # apply_move_to_board's docstring) - stop the
                            # batch here so the next cycle re-reads the
                            # screen instead of planning on stale info.
                            print("[*] Stopping batch after draw/redeal; will re-read the board next cycle.")
                            batch_completed = False
                            break
                        apply_move_to_board(board, move)

                    # solve()'s `solved` flag only certifies a winning path exists
                    # from the analyzed position, not that this cycle executed all
                    # of it - only treat the game as finished once the full path
                    # has actually landed on the board.
                    solved = solved and batch_completed and len(batch) == len(path)
                    if solved:
                        print("[*] GAME SOLVED! All cards are on foundation.")
                        log_event("game_solved", cycle=cycle_number)
                else:
                    if solved:
                        print("[*] GAME SOLVED! All cards are on foundation.")
                        log_event("game_solved", cycle=cycle_number)
                    else:
                        print("[*] No moves found. Board might already be solved or no path exists.")
                        log_event("no_move_selected", cycle=cycle_number, solver="search")

            cycle_seconds = time.perf_counter() - cycle_started
            log_event("cycle_finished", cycle=cycle_number, duration_seconds=cycle_seconds)

            if sim_mode or solved:
                break

            print(f"[*] Waiting for UI update ({args.interval}s)...")
            time.sleep(args.interval)

    except KeyboardInterrupt:
        interrupted = True
        print("\n[*] Interrupted by user. Shutting down cleanly...")
        log_event("session_interrupted", cycle=cycle_number)
    finally:
        if args.calibrate_swipes:
            print("[*] Swipe calibration summary:")
            for duration in args.calibration_durations:
                samples = [r for r in calibration_results if r["duration_ms"] == duration]
                passes = sum(1 for r in samples if r["success"])
                print(f"  {duration}ms: {passes}/{len(samples)} passed")
            log_event("swipe_calibration_summary", results=calibration_results)
        if capture_worker is not None:
            capture_worker.stop()
        if logcat_monitor is not None:
            logcat_monitor.stop()
            if logcat_started:
                log_event("logcat_stopped", path=logcat_path)
        log_event(
            "session_finished",
            cycles=cycle_number,
            interrupted=interrupted,
        )
        if session_logger is not None:
            print(f"[*] Structured session log: {session_logger.path}")
            session_logger.close()
        if logcat_started and logcat_path is not None:
            print(f"[*] Raw logcat file: {logcat_path}")


if __name__ == "__main__":
    main()
