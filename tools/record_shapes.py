"""Guided recording of hand-shape training data.
   python tools/record_shapes.py --hand right      (then --hand left; add --quick for a dim-light pass)"""
import argparse
import csv
import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import cv2
from camera import Camera
from hands import HandTracker
from gestures import LABELS

OUT = os.path.join(os.path.dirname(__file__), "..", "data", "gestures.csv")
HEADER = ["label", "session", "is_left"] + [f"r{i}" for i in range(63)]
SHAPES = {"open": "OPEN hand (flat, fingers spread)", "fist": "FIST",
          "pinch": "PINCH (OK sign: thumb tip touches index tip)", "thumb": "THUMBS-UP",
          "point": "POINT with the index finger, other fingers curled"}
VIEWS = ["palm toward the camera", "back of the hand toward the camera",
         "hand turned sideways, fingers up", "fingers pointing sideways",
         "fingers pointing down", "hand tilted toward / away from the lens",
         "arm fully extended (far)", "hand close to the camera (20-30 cm)"]
READY, RECORD = 3, 5      # seconds per item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", choices=["left", "right"], required=True, help="which of YOUR hands")
    ap.add_argument("--shapes", nargs="+", choices=LABELS, default=LABELS, help="record only these shapes")
    ap.add_argument("--quick", action="store_true", help="half the views (e.g. for a dim-light pass)")
    args = ap.parse_args()
    is_left = int(args.hand == "left")
    views = VIEWS[::2] if args.quick else VIEWS

    if os.path.exists(OUT) and "is_left" not in open(OUT).readline():
        raise SystemExit("data/gestures.csv is in an old format: delete it and record again.")
    new_file = not os.path.exists(OUT)
    f = open(OUT, "a", newline="")
    w = csv.writer(f)
    if new_file:
        w.writerow(HEADER)

    cam, tracker = Camera(), HandTracker(num_hands=1)
    t0, run_id, last = time.time(), int(time.time()), -1

    def phase(seconds, lines, label=None, session=None):
        """Show prompts; if `label` is given also store the landmarks. Returns 'ok' or 'quit'."""
        nonlocal last
        end, n = time.time() + seconds, 0
        while time.time() < end:
            fr, last = cam.next(last)
            fr = cv2.flip(fr, 1)
            hands = tracker.detect(fr, int((time.time() - t0) * 1000))
            if label and len(hands) == 1:
                w.writerow([label, session, is_left] + [round(float(v), 3) for v in hands[0].flatten()])
                n += 1
            for hd in hands:
                for px, py, _ in hd:
                    cv2.circle(fr, (int(px), int(py)), 3, (0, 255, 255), -1)
            for i, t in enumerate(lines):
                cv2.putText(fr, t, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            tag = f"RECORDING {end - time.time():.0f}s  ({n} frames)" if label \
                else f"get ready... {end - time.time():.0f}s"
            cv2.putText(fr, tag, (10, fr.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            cv2.imshow("record", fr)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                return "quit"
            if k == ord("s"):
                return "ok"
        return "ok"

    plan = [(s, v) for s in args.shapes for v in views]
    for i, (shape, view) in enumerate(plan):
        lines = [f"{args.hand.upper()} hand   [{i + 1}/{len(plan)}]", SHAPES[shape], view,
                 "move slowly; s = skip, q = quit"]
        if phase(READY, lines) == "quit":
            break
        if phase(RECORD, lines, label=shape, session=f"{args.hand}-{run_id}-{i}") == "quit":
            break

    f.close(); tracker.close(); cam.close(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
