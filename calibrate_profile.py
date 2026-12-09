"""Measure a new app's layout from ONE screenshot of a fresh deal.

    adb exec-out screencap -p > fresh.png
    python calibrate_profile.py fresh.png [--out calib_out]

A fresh Klondike deal has 7 columns, column i holding i face-down cards
under one face-up card, and the stock in the top row. From the face-up
cards' white faces this measures column x positions, card width/height,
the tableau top edge, the face-down sliver height and the top-row y. It
prints a suggested game_profiles.py entry and saves every face-up card and
its top-left index strip to --out, ready to be cut into rank/suit templates.

The stacked-card spacing (step) cannot be seen on a fresh deal; measure it
later with --step on a screenshot where one column holds a face-up run.
"""
import argparse
import os
import sys

import cv2
import numpy as np


def white_faces(img, min_w=40, min_h=40):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 60, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]
    return sorted((b for b in boxes if b[2] >= min_w and b[3] >= min_h), key=lambda b: (b[1], b[0]))


def measure_fresh(img):
    h_img, w_img = img.shape[:2]
    boxes = white_faces(img)
    # Tableau cards: the 7 lowest-sitting faces that share a common width.
    by_y = sorted(boxes, key=lambda b: b[1] + b[3], reverse=True)
    tableau = sorted(by_y[:7], key=lambda b: b[0])
    if len(tableau) < 7:
        sys.exit(f"found only {len(tableau)} card faces; is this a fresh deal at full size?")
    xs = [b[0] for b in tableau]
    widths = [b[2] for b in tableau]
    tops = [b[1] for b in tableau]
    card_w = int(np.median(widths))
    card_h = int(tableau[0][3])          # column 0: one face-up card, nothing below
    y_top = tops[0]
    hidden = [(tops[i] - y_top) / i for i in range(1, 7)]
    hidden_h = float(np.median(hidden))
    top_row = [b for b in boxes if b[1] + b[3] < y_top - 10]
    return dict(screen=(w_img, h_img), tableau=tableau, tableau_x=xs, col_width=card_w,
                card_h=card_h, tableau_y_top=y_top, hidden_samples=hidden,
                hidden_card_h=round(hidden_h), top_row=top_row)


def measure_step(img, tableau_x, col_width, card_h):
    """Stacked-card spacing from how much taller than one card each column's
    white face is: every extra is a whole number of steps, so report the
    largest step in 30..80 px that divides all of them (within 2 px)."""
    extras = []
    for i, x in enumerate(tableau_x):
        col = img[:, x:x + col_width]
        faces = white_faces(col, min_w=col_width // 2)
        if not faces:
            continue
        fh = max(b[3] for b in faces)
        if fh > card_h + 10:
            extras.append(fh - card_h)
            print(f"col{i}: face {fh}px tall, +{fh - card_h} over one card")
    if not extras:
        sys.exit("no column holds more than one face-up card; use a mid-game screenshot")
    fits = [s for s in range(30, 81)
            if all(min(e % s, s - e % s) <= 2 for e in extras)]
    if not fits:
        print("no single step fits every column - mid-animation frame? retake it")
    else:
        print(f"step={max(fits)}  (other fits: {fits[:-1]})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default="calib_out")
    ap.add_argument("--step", action="store_true",
                    help="measure stacked-card spacing instead (needs a face-up run on screen)")
    ap.add_argument("--card-h", type=int, help="card height from the fresh-deal run (with --step)")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"cannot read {args.image}")

    m = measure_fresh(img) if not args.step else None
    if args.step:
        base = measure_fresh_safe(img)
        measure_step(img, base["tableau_x"], base["col_width"], args.card_h or base["card_h"])
        return

    os.makedirs(args.out, exist_ok=True)
    for i, (x, y, w, h) in enumerate(m["tableau"]):
        cv2.imwrite(os.path.join(args.out, f"col{i}_card.png"), img[y:y + h, x:x + w])
        # The index strip: top-left corner, rank above suit.
        cv2.imwrite(os.path.join(args.out, f"col{i}_index.png"),
                    img[y:y + int(h * 0.6), x:x + int(w * 0.45)])
    for j, (x, y, w, h) in enumerate(m["top_row"]):
        cv2.imwrite(os.path.join(args.out, f"top{j}.png"), img[y:y + h, x:x + w])

    print(f"screen          {m['screen']}")
    print(f"tableau faces   {m['tableau']}")
    print(f"hidden samples  {[round(v, 1) for v in m['hidden_samples']]}  (should all agree)")
    print(f"top-row faces   {m['top_row']}  (waste/foundation cards, if any)")
    print()
    print("suggested game_profiles.py values:")
    print(f"        screen={m['screen']},")
    print(f"        card_h={m['card_h']},")
    print(f"        hidden_card_h={m['hidden_card_h']},")
    print(f"        tableau_x={tuple(m['tableau_x'])},")
    print(f"        tableau_y_top={m['tableau_y_top']},")
    print(f"        col_width={m['col_width']},")
    print(f"crops written to {args.out}/ - cut rank (top) and suit (below) "
          f"templates from the *_index.png files")


def measure_fresh_safe(img):
    """Column positions for --step mode, where columns are no longer a fresh deal."""
    boxes = white_faces(img)
    by_y = sorted(boxes, key=lambda b: b[1] + b[3], reverse=True)
    cols = sorted(by_y[:7], key=lambda b: b[0])
    return dict(tableau_x=[b[0] for b in cols], col_width=int(np.median([b[2] for b in cols])),
                card_h=min(b[3] for b in cols))


if __name__ == "__main__":
    main()
