"""Per-app screen geometry and art for the board reader and gesture code.

The solver and race policy (freecell_solver, race_policy, stock_history,
solver_state) know nothing about pixels and are shared by every profile.
Only what the bot SEES and where it TOUCHES lives here.

Pick a profile with the SOLI_GAME environment variable (run_bot.sh sets it
from --game). It must be set before board_reader_lib is imported, because
the reader loads its templates at import time.

    ./run_bot.sh                      # default: gs_soli (the original app)
    ./run_bot.sh --game solitaire ... # the free "Solitaire" app

Both apps play the same rules: Klondike, draw 3, 24-card stock, unlimited
deterministic redeals. A profile for a game with different rules would also
need solver changes; this file only covers appearance and layout.
"""
import os

PROFILES = {
    # Original app (com.gs.soli) on the Galaxy A21, 720x1600. These values
    # are the ones the reader shipped with; do not change them here without
    # re-verifying live - see the comments in board_reader_lib.py.
    "gs_soli": dict(
        package="com.gs.soli",
        screen=(720, 1600),               # (width, height)
        template_dir="",                  # templates/, templates_last/, suit_templates/ at repo root
        step=48,
        step_candidates=(48, 50),
        card_h=135,                       # full height of a face-up card
        rank_box=(0, 0, 45, 45),          # (dx, dy, w, h) of the corner rank glyph
        suit_box=(45, 0, 45, 45),         # suit pip sits BESIDE the rank
        last_card_box=(0, 0, 95, 90),     # crop for a fully exposed card
        waste_glyph_box=(2, 2, 38, 45),   # (x0, y0, x1, y1) of a covered fan card's rank
        hidden_card_h=30,
        tableau_x=(10, 111, 212, 313, 414, 512, 611),
        tableau_y_top=507,
        col_width=95,
        foundation_x=(10, 110, 210, 310),
        slot_y=303,
        slot_w=95, slot_h=90,
        waste_scan_x=(410, 650),
        waste_fan_x=(428, 472, 514),
        stock_tap=(662, 368),
        felt_gap=(440, 495, 10, 710),     # (y0, y1, x0, x1): felt that dialogs cover
        felt_hue=(35, 95),
        swipe_ms_min=145,
        swipe_ms_max=215,
        capture_popup_delay_s=0.42,       # only skip cosmetic tails after cards land
        capture_popup_tolerance=0.0065,
        capture_popup_max_box=(104, 104),
        capture_sparkle_bounds=(415, 475, 0.015),  # foundation-only sparkle region
    ),

    # The free, timed "Solitaire" app. Same rules as gs_soli. Card art
    # differs: rank and suit are stacked VERTICALLY in the top-left corner
    # (rank on top, suit below), and on overlapped tableau cards only that
    # top-left strip shows. Spades/clubs solid black, hearts/diamonds bright
    # red; J/Q/K carry simple character art next to the index.
    #
    # NOT CALIBRATED: every number below is a placeholder copied from
    # gs_soli except the suit box, which follows the vertical index. Run
    #   python calibrate_profile.py <screenshot.png>
    # on a fresh deal from the phone and copy the measured values in.
    "solitaire": dict(
        package=None,                     # fill in: adb shell dumpsys window | grep mCurrentFocus
        screen=(720, 1600),
        template_dir="profiles/solitaire",
        step=48,
        step_candidates=(48,),
        card_h=135,
        rank_box=(0, 0, 40, 40),
        suit_box=(0, 40, 40, 34),         # suit pip directly BELOW the rank
        last_card_box=(0, 0, 95, 90),
        waste_glyph_box=(2, 2, 38, 40),
        hidden_card_h=30,
        tableau_x=(10, 111, 212, 313, 414, 512, 611),
        tableau_y_top=507,
        col_width=95,
        foundation_x=(10, 110, 210, 310),
        slot_y=303,
        slot_w=95, slot_h=90,
        waste_scan_x=(410, 650),
        waste_fan_x=(428, 472, 514),
        stock_tap=(662, 368),
        felt_gap=(440, 495, 10, 710),
        felt_hue=(35, 95),
        calibrated=False,
    ),
}

DEFAULT = "gs_soli"
NAME = os.environ.get("SOLI_GAME", DEFAULT)
if NAME not in PROFILES:
    raise SystemExit(f"unknown SOLI_GAME={NAME!r}; choose one of {sorted(PROFILES)}")
P = PROFILES[NAME]
