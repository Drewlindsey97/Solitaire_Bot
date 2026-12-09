import cv2
import glob
import os
from collections import OrderedDict
import numpy as np

from game_profiles import P as _P, NAME as GAME_PROFILE

# Vertical distance between stacked face-up cards. The current game on the
# Galaxy A21 spaces cards 48 px apart; older recordings in Gameplay/ fit
# 50 px. A fixed 50 drifted 2 px per card on the live layout, so the crops on
# an 11-card column landed 20 px low - live on 2026-10-10 the bottom 3S was
# read from its centre "3" as 8C. column_step() picks, per column, the
# spacing whose whole number of cards best fits the measured height.
STEP = _P["step"]
STEP_CANDIDATES = tuple(_P["step_candidates"])
CARD_H = _P["card_h"]


def column_step(revealed_span):
    best, best_err = STEP, None
    for step in STEP_CANDIDATES:
        rows = (revealed_span - CARD_H) / step
        if rows < 1.5:  # too short to tell; drift is negligible anyway
            return STEP
        err = abs(rows - round(rows))
        if best_err is None or err < best_err - 1e-9:
            best, best_err = step, err
    return best
RANK_X_OFF, RANK_Y_OFF, RANK_W, RANK_H = _P["rank_box"]
# The suit pip sits beside the rank digit in the same top corner index, not
# below it: mirror the rank patch's box onto the right half of the card.
# (The old offset (5, 42, 35, 22) undershot into rank-glyph tail pixels
# instead of the actual suit icon - see suit-detection investigation notes.)
SUIT_X_OFF, SUIT_Y_OFF, SUIT_W, SUIT_H = _P["suit_box"]
LAST_X_OFF, LAST_Y_OFF, LAST_W, LAST_H = _P["last_card_box"]
PAD = 15
HIDDEN_CARD_H = _P["hidden_card_h"]
TOP_RESIDUAL_TOLERANCE = 5

# fixed x-start positions for each tableau column (UI layout doesn't move)
TABLEAU_X = list(_P["tableau_x"])
TABLEAU_Y_TOP = _P["tableau_y_top"]
COL_WIDTH = _P["col_width"]

# Confirmed live against the real device: the 4 boxes at this position are
# the foundation piles (dragging an out-of-sequence card there is rejected,
# and an exposed Ace has been observed auto-completing into one of these
# boxes) - not free cells. The game has no free cells at all.
FOUNDATION_X = list(_P["foundation_x"])
SLOT_Y = _P["slot_y"]
SLOT_W, SLOT_H = _P["slot_w"], _P["slot_h"]

# The waste pile (draw-3 stock reveal) renders fanned/overlapping in this
# UI - only the frontmost card shows in full, cards behind it show just a
# sliver of their own corner rank digit - so a single fixed x either misses
# cards or bleeds across several (a single x=472 crop was observed pulling
# in two different cards' digits at once). WASTE_SCAN_X0 starts just past
# foundation slot 4's right edge (310 + SLOT_W = 405) so foundation content
# already handled by read_slot() below can't bleed in and get mistaken for
# a waste card.
WASTE_SCAN_X0, WASTE_SCAN_X1 = _P["waste_scan_x"]
WASTE_PEAK_THRESHOLD = 0.65

# A card's landing/score-popup animation can briefly obscure a foundation
# slot's rank+suit crop, producing a match against noise instead of the
# real card. This score cutoff is only a FIRST-line filter for the deepest
# garbage (confirmed live at 0.24-0.25 for fully covered slots): measured
# across the full Gameplay corpus, animation garbage also scores 0.32-0.72
# (frame_0006 read a K-of-spades at 0.32 over a slot that really held a 3)
# while genuine weak reads sit at 0.32-0.34, so score alone CANNOT separate
# the two. The real defense is the temporal validation in
# solitaire_auto_bot.py (foundations only grow, suits never change), which
# rejects impossible jumps regardless of score.
MIN_FOUNDATION_SCORE = 0.3

# Confirmed live by tapping through an entire stock cycle: 24 cards, drawn
# 3 at a time (8 taps initially), then unlimited, deterministic redeals of
# the remaining waste cards in their original order. The deal shape
# is always the classic 1-7 tableau triangle (28 cards), so stock is always
# the fixed remainder: 52 - 28 = 24.
STOCK_TOTAL = 24
# Confirmed live: tapping this position both draws the next 3 cards and,
# once the stock is exhausted, triggers the redeal - same physical button,
# the game itself decides which behavior applies.
STOCK_TAP_X, STOCK_TAP_Y = _P["stock_tap"]

from pathlib import Path

def load_templates(folder):
    # Resolve folder relative to this module file so imports from other
    # working directories still find the packaged template images.
    base = Path(__file__).parent
    search_dir = base / _P["template_dir"] / folder
    t = {}
    if not search_dir.exists():
        # graceful: return empty dict and let callers handle missing templates
        return t
    for path in glob.glob(str(search_dir / "*.png")):
        name = os.path.splitext(os.path.basename(path))[0]
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            # skip unreadable files
            continue
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        t[name] = binary
    return t

TEMPLATES = load_templates("templates")
TEMPLATES_LAST = load_templates("templates_last")


def _mask_suit_pip(binary):
    """Blank the corner suit pip of a full-card binary image.

    Full-card templates carry their suit pip, and two ranks of the same suit
    share an identical pip in the same place - live 2026-10-10 a 3H on a
    foundation matched the 2H template (0.853) over 3H (0.850). Rank is
    decided on the digit and the centre numeral only; suit has its own
    matcher.
    """
    out = binary.copy()
    out[SUIT_Y_OFF:SUIT_Y_OFF + SUIT_H, SUIT_X_OFF:SUIT_X_OFF + SUIT_W] = 0
    return out


TEMPLATES_LAST_RANK_ONLY = {name: _mask_suit_pip(t) for name, t in TEMPLATES_LAST.items()}
SUIT_TEMPLATES = load_templates("suit_templates")


class _ExactPatchCache:
    """Small, collision-safe cache for recognition of unchanged image patches.

    The capture loop deliberately waits for a settled frame, but most cards do
    not move between two reads.  Template matching the same pixels again is
    pure cost.  The cache stores a byte-for-byte snapshot and checks it on a
    hit, rather than trusting a lossy image hash.  Thus a changed card, an
    animation, and even a theoretical hash collision always fall through to
    the original recognition code.

    It is intentionally bounded: this is a latency optimization, not another
    source of unbounded session state.
    """

    def __init__(self, capacity=512):
        self.capacity = capacity
        self._entries = OrderedDict()

    def get_or_compute(self, kind, patch, compute):
        # Cropped OpenCV views are often non-contiguous.  tobytes() both gives
        # a stable representation and lets the equality check be exact.
        pixels = patch.tobytes()
        key = (kind, patch.shape, hash(pixels), len(pixels))
        entries = self._entries.get(key)
        if entries is not None:
            for saved_pixels, value in entries:
                if saved_pixels == pixels:
                    self._entries.move_to_end(key)
                    return value

        value = compute()
        if entries is None:
            entries = []
            self._entries[key] = entries
        entries.append((pixels, value))
        self._entries.move_to_end(key)
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
        return value


# Cache only pixel-identical OCR inputs.  Recognition remains fail-closed and
# uses the same matcher on every cache miss.
_PATCH_CACHE = _ExactPatchCache()

# Red-ink gate: red hue (OpenCV hue wraps at 180 - this game's red ink is
# crimson at h~168, so the upper band must reach down to 150) AND heavily
# saturated. Black-ink gate: dark and near-neutral (black ink and its gray
# anti-aliasing have low saturation). Dark background content - green felt
# (h~60-90, saturated), brown frame shadows, gold/amber popup glow - fails
# both gates and is ignored entirely.
RED_HUE_LO, RED_HUE_HI = 15, 150
RED_SAT_MIN = 150
BLACK_SAT_MAX = 60
# Verdict cutoff: red-pixel share of ALL dark pixels. Corpus-measured
# extremes are 0.276 (highest black pip, a straddled crop polluted by a
# neighboring red pip) vs 0.308 (lowest genuine red pip, same straddle
# problem in reverse) - NOT comfortably separated, which is why the
# ambiguity band below exists.
RED_SHARE_CUTOFF = 0.3
# Confidence: share of red ink among ink pixels only (background excluded,
# so occlusion can't dilute it). Measured across all 2,968 corpus crops,
# 99% of reads sit outside [0.20, 0.55]; every crop inside the band was
# either a crop straddling two cards' pips or animation garbage - exactly
# the reads that must not be trusted silently.
AMBIG_INK_FRAC_LO, AMBIG_INK_FRAC_HI = 0.20, 0.55
MIN_INK_PIXELS = 5

def classify_suit_color(patch):
    """Classify a suit-pip crop as RED or BLACK.

    Returns (color, confident). color is "RED"/"BLACK"/"?"; confident is
    False when the ink evidence is mixed or absent - a crop straddling two
    cards, an animation graphic covering the pip, or an empty crop - and
    the caller must treat the read as unresolved (zero its score) rather
    than trust the guess. A fully-covered slot (e.g. a "+20" popup) has no
    ink at all, so this also catches obscured reads whose template score
    happens to look plausible.
    """
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    dark = gray < 200
    n_dark = dark.sum()
    if n_dark < 5:
        return "?", False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    red_ink = dark & ((h <= RED_HUE_LO) | (h >= RED_HUE_HI)) & (s > RED_SAT_MIN)
    black_ink = dark & (s < BLACK_SAT_MAX)
    n_red, n_black = int(red_ink.sum()), int(black_ink.sum())
    if n_red + n_black < MIN_INK_PIXELS:
        return "?", False
    color = "RED" if n_red / n_dark > RED_SHARE_CUTOFF else "BLACK"
    ink_frac = n_red / (n_red + n_black)
    confident = (color == "RED" and ink_frac >= AMBIG_INK_FRAC_HI) or \
                (color == "BLACK" and ink_frac <= AMBIG_INK_FRAC_LO)
    return color, confident

def _binarize(patch):
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def _match_rank_binary(binary, template_set, mask_suit=False):
    if mask_suit:
        binary = _mask_suit_pip(binary)
    padded = cv2.copyMakeBorder(binary, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=0)

    best_name, best_score = "?", -1
    for name, tmpl in template_set.items():
        if tmpl.shape[0] > padded.shape[0] or tmpl.shape[1] > padded.shape[1]:
            continue
        result = cv2.matchTemplate(padded, tmpl, cv2.TM_CCOEFF_NORMED)
        score = result.max()
        if score > best_score:
            best_score = score
            best_name = name
    # Rank templates support multiple named variants per rank, using the
    # same file scheme suits already use ("2_live.png" is a variant of
    # "2"): collapse the winning variant back to its base name.
    # match_suit's own collapse then becomes a no-op, which is fine.
    return best_name.split("_")[0], best_score


def match_rank(patch, template_set, mask_suit=False):
    return _match_rank_binary(_binarize(patch), template_set, mask_suit=mask_suit)

# Suit templates (S/H/D/C) are matched with the exact same shape-matching
# approach as rank templates - match_rank() is generic over its template
# set, so it's reused as-is rather than duplicating the logic. Spade and
# club in particular are close enough in shape that a single example per
# suit produces near-tied scores (measured ~0.92 vs ~0.91 on a real
# misclassification), so suit templates support multiple named variants
# per suit (files "S_1.png", "S_2.png", ...) and match_suit() collapses
# the winning variant back down to its base suit letter.
#
# color is required and narrows the template set to the 2 same-color
# candidates (S/C for BLACK, H/D for RED) before matching. classify_suit_color
# is reliable on its own (color, unlike shape, isn't confusable), so this
# guarantees a black card can never be scored against a red template (or
# vice versa) - a cross-color mismatch measured in practice (a black
# card's best raw template score sometimes lands on a red suit) that pure
# shape-matching over all 4 templates can't rule out on its own.
# Club vs spade by shape, not template score. Template scores for the two
# black suits can nearly tie (live 2026-10-10: a QC scored 0.917 against a
# spade template and 0.898 against the best club template and was read as
# QS). Solidity - pip area over its convex-hull area - separates them
# cleanly: a club's three lobes leave notches (corpus median 0.804, p95
# 0.806) while a spade's single outline fills its hull (median 0.843, p5
# about 0.825 when anti-aliasing softens it). Only a clean, pip-sized,
# uncropped blob is trusted; anything else falls back to the templates.
CLUB_SOLIDITY_MAX = 0.815
SPADE_SOLIDITY_MIN = 0.82
PIP_MIN_SIDE, PIP_MAX_SIDE = 20, 34
PIP_MIN_AREA, PIP_MAX_AREA = 300, 650


def _black_pip_suit_binary(binary):
    """Return "C", "S", or None from an already-binarized pip image."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    x, y, w, h = cv2.boundingRect(contour)
    if not (PIP_MIN_AREA <= area <= PIP_MAX_AREA
            and PIP_MIN_SIDE <= w <= PIP_MAX_SIDE and PIP_MIN_SIDE <= h <= PIP_MAX_SIDE):
        return None
    ph, pw = binary.shape
    if x <= 0 or y <= 0 or x + w >= pw or y + h >= ph:
        return None  # cut off by the crop edge: shape is incomplete
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    if hull_area <= 0:
        return None
    solidity = area / hull_area
    if solidity <= CLUB_SOLIDITY_MAX:
        return "C"
    if solidity >= SPADE_SOLIDITY_MIN:
        return "S"
    return None


def black_pip_suit(patch):
    """Return "C", "S", or None (no confident shape verdict) for a black pip."""
    return _black_pip_suit_binary(_binarize(patch))


def _match_suit_binary(binary, color, template_set=SUIT_TEMPLATES):
    if color not in ("BLACK", "RED"):
        # Fail closed: with no color evidence, matching across all 4
        # templates is exactly the cross-color mismatch the comment above
        # says color-gating exists to prevent (near-tied spade/heart-class
        # shapes), and the result could still carry a passable score.
        return "?", 0.0
    candidates = {"S", "C"} if color == "BLACK" else {"H", "D"}
    narrowed = {
        name: tmpl for name, tmpl in template_set.items() if name.split("_")[0] in candidates
    }
    name, score = _match_rank_binary(binary, narrowed)
    suit = name.split("_")[0]
    if color == "BLACK":
        shape_suit = _black_pip_suit_binary(binary)
        if shape_suit is not None and shape_suit != suit:
            # Trust the shape; report the best template score for that suit
            # so downstream confidence still reflects a real match.
            _, score = _match_rank_binary(binary, {
                n: t for n, t in narrowed.items() if n.split("_")[0] == shape_suit
            })
            suit = shape_suit
    return suit, score


def match_suit(patch, color, template_set=SUIT_TEMPLATES):
    if color not in ("BLACK", "RED"):
        return "?", 0.0
    return _match_suit_binary(_binarize(patch), color, template_set=template_set)


def _cached_rank(patch, template_set, kind, mask_suit=False):
    """Run rank recognition, reusing a result for identical binarized glyphs."""
    binary = _binarize(patch)
    if mask_suit:
        binary = _mask_suit_pip(binary)
    return _PATCH_CACHE.get_or_compute(
        ("rank_bin", kind), binary,
        lambda: _match_rank_binary(binary, template_set, mask_suit=False),
    )


def _cached_suit(patch, color):
    """Run color-gated suit recognition with the same exact-binary guard."""
    if color not in ("BLACK", "RED"):
        return "?", 0.0
    binary = _binarize(patch)
    return _PATCH_CACHE.get_or_compute(
        ("suit_bin", color), binary,
        lambda: _match_suit_binary(binary, color),
    )


def detect_waste_slots(img):
    """Cached wrapper around the full, conservative waste-strip matcher."""
    # Key on binarized strips so minor H.264 LSB noise on unchanged waste cards
    # still hits the cache without ever diverging from uncached matching.
    bin_a = _binarize(img[SLOT_Y:SLOT_Y + RANK_H, WASTE_SCAN_X0:WASTE_SCAN_X1])
    bin_b = _binarize(img[SLOT_Y:SLOT_Y + LAST_H, WASTE_SCAN_X0:WASTE_SCAN_X1])
    slots = _PATCH_CACHE.get_or_compute(
        ("waste_slots_bin",), np.concatenate([bin_a.ravel(), bin_b.ravel()]),
        lambda: tuple(_detect_waste_slots_from_binaries(bin_a, bin_b)),
    )
    return list(slots)


def _detect_waste_slots_uncached(img):
    bin_a = _binarize(img[SLOT_Y:SLOT_Y + RANK_H, WASTE_SCAN_X0:WASTE_SCAN_X1])
    bin_b = _binarize(img[SLOT_Y:SLOT_Y + LAST_H, WASTE_SCAN_X0:WASTE_SCAN_X1])
    return _detect_waste_slots_from_binaries(bin_a, bin_b)


def _detect_waste_slots_from_binaries(bin_a, bin_b):
    """Dynamically locate each visible waste-pile card's corner rank digit,
    instead of reading a single fixed x-coordinate. Cards behind the
    frontmost one only reveal a sliver of their own corner index, so
    contour/bbox segmentation can't separate them (overlapping cards fuse
    into one blob) - this scans the whole waste band with the existing
    rank templates via sliding-window template matching (cv2.matchTemplate
    naturally scores every x-shift in one call) and returns one (x, rank,
    score) per local peak above threshold. An empty waste (nothing drawn
    yet, or just after a redeal) simply produces no peak, so this adapts
    to however many of the up-to-3 drawn cards are currently showing
    without needing to know that count in advance.
    """
    def scan(template_set, binary):
        padded = cv2.copyMakeBorder(binary, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=0)
        best_score, best_name = None, None
        for name, tmpl in template_set.items():
            if tmpl.shape[0] > padded.shape[0] or tmpl.shape[1] > padded.shape[1]:
                continue
            result = cv2.matchTemplate(padded, tmpl, cv2.TM_CCOEFF_NORMED)
            row = result.max(axis=0)
            if best_score is None:
                best_score, best_name = row, np.full(row.shape, name, dtype=object)
            else:
                mask = row > best_score
                best_score = np.where(mask, row, best_score)
                best_name[mask] = name
        return best_score, best_name

    # TEMPLATES catches piles partially covered by the fan (compact corner
    # index only); TEMPLATES_LAST catches the frontmost, fully-open pile
    # (bigger center digit) - take whichever scores higher at each x.
    score_a, name_a = scan(TEMPLATES, bin_a)
    score_b, name_b = scan(TEMPLATES_LAST, bin_b)
    length = min(len(score_a), len(score_b))
    score = np.maximum(score_a[:length], score_b[:length])
    name = np.where(score_a[:length] >= score_b[:length], name_a[:length], name_b[:length])

    slots = []
    i = 0
    while i < length:
        if score[i] > WASTE_PEAK_THRESHOLD:
            j = i
            while j < length and score[j] > WASTE_PEAK_THRESHOLD:
                j += 1
            peak = i + int(np.argmax(score[i:j]))
            x = WASTE_SCAN_X0 + peak - PAD
            # A peak inside the left padding margin (x < WASTE_SCAN_X0)
            # is matching zero-padding plus band-edge bleed, not a card -
            # observed live as a phantom score-0 read at x=401 that taxed
            # every cycle with unreliable-frame retries.
            if peak >= PAD:
                slots.append((x, str(name[peak]).split("_")[0],
                              round(float(score[peak]), 2)))
            i = j
        else:
            i += 1
    # Multiple adjacent peaks can describe the same printed rank. Real
    # fan corners are ~42px apart; merge only peaks within 20px.
    unique = []
    for slot in sorted(slots, key=lambda slot: slot[2], reverse=True):
        if all(abs(slot[0] - kept[0]) >= 20 for kept in unique):
            unique.append(slot)
    return sorted(unique, key=lambda slot: slot[0])

def detect_column_height(img, x):
    """Detect how tall the card stack in this column currently is, using
    white-region contour detection (same approach as find_cards.py).

    The white mask only picks up face-up (revealed) cards; face-down cards at
    the top of a column render as a uniform ~30px sliver per card that the
    mask doesn't see, so the revealed region's top edge sits that much lower
    than the column origin. Returns (height, hidden_count, reliable):
    - height: pixel bottom of the revealed region (unchanged meaning from
      before hidden-card support)
    - hidden_count: how many face-down cards sit above the revealed region,
      inferred from that top offset
    - reliable: False when the top offset doesn't cleanly fit a whole number
      of hidden cards (~30px each) - a sign of a mid-animation render rather
      than a real, stable hidden-card count
    """
    col_slice = img[TABLEAU_Y_TOP:, x:x+COL_WIDTH]
    hsv = cv2.cvtColor(col_slice, cv2.COLOR_BGR2HSV)
    lower_white = np.array([0, 0, 180])
    upper_white = np.array([180, 60, 255])
    mask = cv2.inRange(hsv, lower_white, upper_white)

    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, 0, True

    max_y, min_y = 0, None
    for c in contours:
        cx, cy, cw, ch = cv2.boundingRect(c)
        if cw > 30 and ch > 20:
            max_y = max(max_y, cy + ch)
            min_y = cy if min_y is None else min(min_y, cy)

    if min_y is None:
        return 0, 0, True

    hidden_count = round(min_y / HIDDEN_CARD_H)
    residual = abs(min_y - hidden_count * HIDDEN_CARD_H)
    reliable = residual <= TOP_RESIDUAL_TOLERANCE
    return max_y, hidden_count, reliable  # bottom pixel of the revealed region

def gameplay_screen_reason(img):
    """Check the calibrated felt gap, which menus/results panels cover."""
    w, h = _P["screen"]
    if img is None or img.shape[:2] != (h, w):
        return f"screen dimensions do not match the calibrated {w}x{h} layout"
    y0, y1, x0, x1 = _P["felt_gap"]
    gap = img[y0:y1, x0:x1]
    hsv = cv2.cvtColor(gap, cv2.COLOR_BGR2HSV)
    felt = ((hsv[..., 0] >= _P["felt_hue"][0]) & (hsv[..., 0] <= _P["felt_hue"][1])
            & (hsv[..., 1] >= 70) & (hsv[..., 2] >= 65))
    if float(felt.mean()) < .65:
        return "gameplay is covered by a dialog, results screen, or menu"
    return None

def read_board(frame_path):
    img = cv2.imread(frame_path)
    if img is None:
        raise FileNotFoundError(frame_path)

    return read_board_image(img)

def read_board_image(img):
    """Read the same BGR pixels directly, without a PNG decode round trip."""
    board = {}
    for col_idx, x in enumerate(TABLEAU_X):
        height, hidden_count, reliable = detect_column_height(img, x)
        col_cards = []

        if height < 100:  # empty or noise, treat as empty column
            board[f"col{col_idx}"] = col_cards
            continue

        revealed_span = height - hidden_count * HIDDEN_CARD_H
        step = column_step(revealed_span)
        num_rows = round((revealed_span - CARD_H) / step) + 1
        num_rows = max(1, num_rows)

        # face-down cards have no readable rank; represent them as unknown
        # rather than feeding their pixels into the rank matcher
        col_cards.extend({"rank": "?", "suit": "?", "color": "?", "score": 0.0} for _ in range(hidden_count))

        y_start = TABLEAU_Y_TOP + hidden_count * HIDDEN_CARD_H
        for row in range(num_rows):
            y = y_start + int(round(row * step))
            is_last = (row == num_rows - 1)

            # The suit pip lives in the same top-corner index box regardless
            # of whether this is a compact stacked row or a fully-revealed
            # "last" card - both render the small rank+suit index at the
            # same relative position, so one crop formula covers both.
            suit_patch = img[y+SUIT_Y_OFF:y+SUIT_Y_OFF+SUIT_H, x+SUIT_X_OFF:x+SUIT_X_OFF+SUIT_W]
            color, color_confident = classify_suit_color(suit_patch)
            suit, suit_score = _cached_suit(suit_patch, color)

            if is_last:
                rank_patch = img[y+LAST_Y_OFF:y+LAST_Y_OFF+LAST_H, x+LAST_X_OFF:x+LAST_X_OFF+LAST_W]
                name, score = _cached_rank(
                    rank_patch, TEMPLATES_LAST_RANK_ONLY, "last", mask_suit=True,
                )
            else:
                rank_patch = img[y+RANK_Y_OFF:y+RANK_Y_OFF+RANK_H, x+RANK_X_OFF:x+RANK_X_OFF+RANK_W]
                name, score = _cached_rank(rank_patch, TEMPLATES, "stacked")

            score = min(score, suit_score)

            # a top offset that doesn't cleanly fit a whole number of hidden
            # cards means this frame is mid-animation, not a stable state -
            # every row crop here is misaligned regardless of match_rank's score
            # mixed red/black ink evidence (a crop straddling two cards, or
            # an animation graphic over the pip) means the color - and so
            # the suit - is a coin flip; zero the score so state builders
            # treat the card as unresolved instead of trusting a guess
            if not reliable or not color_confident:
                score = 0.0

            col_cards.append({"rank": name, "suit": suit, "color": color, "score": round(float(score), 2)})

        board[f"col{col_idx}"] = col_cards

    def read_slot(x):
        patch = img[SLOT_Y:SLOT_Y+SLOT_H, x:x+SLOT_W]
        # The empty felt slot has a printed A and border, which can match
        # a rank template despite containing no card. Require a white face.
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        white_face = (hsv[..., 1] < 80) & (hsv[..., 2] > 200)
        if float(white_face.mean()) < .25:
            return None
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        if gray.std() < 15:
            return None
        name, score = _cached_rank(patch, TEMPLATES_LAST_RANK_ONLY, "slot", mask_suit=True)
        suit_patch = img[SLOT_Y+SUIT_Y_OFF:SLOT_Y+SUIT_Y_OFF+SUIT_H, x+SUIT_X_OFF:x+SUIT_X_OFF+SUIT_W]
        color, color_confident = classify_suit_color(suit_patch)
        suit, suit_score = _cached_suit(suit_patch, color)
        score = min(score, suit_score)
        # reliable is the producer-side trust verdict every consumer should
        # honor (build_solver_state does): an occupied-looking slot whose
        # ink evidence is mixed/absent or whose score is below the
        # first-line cutoff must not be trusted as a real card this frame.
        reliable = bool(color_confident and score >= MIN_FOUNDATION_SCORE)
        return {"rank": name, "suit": suit, "color": color,
                "score": round(float(score), 2), "reliable": reliable}

    # Foundation piles are 4 separate, non-overlapping boxes (unlike the
    # fanned waste pile below), so the same per-x read_slot() used for
    # tableau "last card" reads applies directly - one clean crop per box.
    board["foundation"] = [read_slot(x) for x in FOUNDATION_X]

    waste = []
    for x, rank, rank_score in detect_waste_slots(img):
        suit_patch = img[SLOT_Y+SUIT_Y_OFF:SLOT_Y+SUIT_Y_OFF+SUIT_H, x+SUIT_X_OFF:x+SUIT_X_OFF+SUIT_W]
        color, color_confident = classify_suit_color(suit_patch)
        suit, suit_score = _cached_suit(suit_patch, color)
        score = min(rank_score, suit_score)
        if not color_confident:
            score = 0.0
        # keep the source x so callers can find the current playable
        # (frontmost = last = highest x) card's tap/swipe position
        waste.append({"rank": rank, "suit": suit, "color": color, "score": round(float(score), 2),
                      "rank_score": round(float(rank_score), 2), "x": x})
    # Covered cards cannot be played and their suit pip is occluded: the
    # suit crop above lands on the NEXT card in the fan, so its suit (and
    # colour, ~coin-flip) are never trusted. The corner rank glyph itself is
    # fully visible, though, and its ink colour is unambiguous (60/60 rank
    # and colour on the hand-labelled Gameplay fan crops, vs 45/60 colour
    # from the occluded pip crop). Record rank + glyph colour so
    # build_solver_state can pin the suit by elimination (card counting).
    for card in waste[:-1]:
        card["covered"] = True
        x = card["x"]
        gx0, gy0, gx1, gy1 = _P["waste_glyph_box"]
        glyph = img[SLOT_Y + gy0:SLOT_Y + gy1, x + gx0:x + gx1]
        glyph_color, glyph_confident = classify_suit_color(glyph)
        card["glyph_color"] = glyph_color if glyph_confident else "?"
    board["waste"] = waste

    return board
