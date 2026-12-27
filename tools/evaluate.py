"""Robustness test. Records short clips of 16 situations once, then replays them through the pipeline
so that any setting can be compared on identical frames.
   python tools/evaluate.py                    record clips, then evaluate
   python tools/evaluate.py --replay           evaluate saved clips only
   python tools/evaluate.py --replay --no-yolo / --no-enhance    compare settings"""
import argparse
import glob
import os
import shutil
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import cv2
import hands as hands_mod
from camera import Camera
from gestures import GestureClassifier, fuse, pick_yolo
from hands import HandTracker

SECONDS = 5
ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
CLIPS = os.path.join(ROOT, "clips")
FAIL_DIR = os.path.join(ROOT, "failures")
LOG = os.path.join(ROOT, "evaluation_log.txt")

CONDITIONS = [   # (name, what to do, expected shape or None, is a hand present?)
    ("hands down", "Hands out of view, sit normally", None, False),
    ("open near", "OPEN hand, palm to camera, about 30 cm away", "open", True),
    ("open far", "OPEN hand, arm fully extended", "open", True),
    ("palm sideways", "OPEN hand, palm facing left, fingers up", "open", True),
    ("back of hand", "OPEN hand, BACK of the hand to the camera", "open", True),
    ("fingers at camera", "OPEN hand, fingers pointing at the camera", "open", True),
    ("rotated 90", "OPEN hand, fingers pointing sideways (left)", "open", True),
    ("upside down", "OPEN hand, fingers pointing DOWN", "open", True),
    ("fist", "FIST, move it around slowly, vary the angle", "fist", True),
    ("pinch", "PINCH (OK sign), move it around slowly", "pinch", True),
    ("thumb", "THUMBS-UP, move it around slowly", "thumb", True),
    ("point", "POINT with the index finger, move it around slowly", "point", True),
    ("fast motion", "Wave an open hand quickly side to side", None, True),
    ("edge of frame", "Open hand half out of the frame", None, True),
    ("dim light", "Main light OFF (screen light only), open hand", "open", True),
    ("backlit", "Bright window or lamp BEHIND you, open hand", "open", True),
]


def folder_of(name):
    return os.path.join(CLIPS, name.replace(" ", "_"))


def show(frame, lines):
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imshow("evaluate", frame)
    return cv2.waitKey(1) & 0xFF


def record():
    """Guided capture: each condition becomes a folder of JPEGs. No processing while recording."""
    cam, last = Camera(), -1
    for name, text, _, _ in CONDITIONS:
        key = 0
        while key not in (ord(" "), ord("s"), ord("q")):
            frame, last = cam.next(last)
            key = show(cv2.flip(frame, 1), [f"[{name}]", text, "SPACE = start, s = skip, q = quit"])
        if key == ord("q"):
            break
        if key == ord("s"):
            continue
        for sec in (2, 1):
            end = time.time() + 1
            while time.time() < end:
                frame, last = cam.next(last)
                show(cv2.flip(frame, 1), [f"[{name}]  starting in {sec}...", text])
        folder = folder_of(name)
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
        t0 = time.time()
        end = t0 + SECONDS
        while time.time() < end:
            frame, last = cam.next(last)
            frame = cv2.flip(frame, 1)
            ts = int((time.time() - t0) * 1000)
            cv2.imwrite(os.path.join(folder, f"{ts:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            show(frame, [f"[{name}]  recording {max(0.0, end - time.time()):.1f} s"])
    cam.close()
    cv2.destroyAllWindows()


def evaluate(args):
    clf, yolo = GestureClassifier(), None
    if not args.no_yolo:
        try:
            from extras import YoloShapes
            yolo = YoloShapes()
        except Exception as e:
            print("YOLO unavailable:", e)
    is_left = args.hand == "left"
    side = "left" if is_left else "right"
    tag = f"enh{int(not args.no_enhance)}_yolo{int(yolo is not None)}"
    fail_dir = os.path.join(FAIL_DIR, tag)
    shutil.rmtree(fail_dir, ignore_errors=True)
    os.makedirs(fail_dir)

    results = []
    for name, _, expected, present in CONDITIONS:
        files = sorted(glob.glob(os.path.join(folder_of(name), "*.jpg")))[::args.step]
        if not files:
            continue
        tracker = HandTracker(num_hands=2)               # fresh tracker for every clip
        c = dict(n=0, mp=0, yolo=0, shape_mp=0, shape_fused=0, ms=0.0, fails=0)
        for path in files:
            ts = int(os.path.basename(path)[:-4])
            frame = cv2.imread(path)
            w = frame.shape[1]
            a = time.perf_counter()
            hands = tracker.detect(frame, ts)
            hand = hands[0] if hands else None
            dets = yolo.detect(frame) if yolo else []
            c["ms"] += (time.perf_counter() - a) * 1000
            mp_res = clf.predict_conf(hand, is_left) if hand is not None else None
            y_res = pick_yolo(dets, hand, w, side) if yolo else None
            c["n"] += 1
            c["mp"] += hand is not None
            c["yolo"] += any(d["conf"] >= 0.5 for d in dets)
            if expected:
                c["shape_mp"] += (mp_res is not None and mp_res[1] >= 0.6 and mp_res[0] == expected)
                c["shape_fused"] += fuse(mp_res, y_res) == expected
            if present and hand is None and c["fails"] < 15 and c["n"] % 3 == 0:
                cv2.imwrite(os.path.join(fail_dir, f"{name.replace(' ', '_')}_{c['n']}.jpg"), frame)
                c["fails"] += 1
        tracker.close()
        results.append((name, present, expected, c))

    flags = f"hand={args.hand} enhance={not args.no_enhance} yolo={yolo is not None} step={args.step}"
    lines = [f"--- {time.strftime('%Y-%m-%d %H:%M')}  {flags}",
             "(percent of ALL frames in the clip)",
             f"{'condition':20}{'hand found':>11}{'yolo sees':>11}{'shape MP':>10}{'+YOLO':>8}{'ms/frame':>10}"]
    for name, present, expected, c in results:
        n = max(c["n"], 1)
        mp = f"{100 * c['shape_mp'] / n:.0f}%" if expected else "-"
        fu = f"{100 * c['shape_fused'] / n:.0f}%" if expected and yolo else "-"
        note = "" if present else "   <- phantom rate, want 0%"
        lines.append(f"{name:20}{100 * c['mp'] / n:10.0f}%{100 * c['yolo'] / n:10.0f}%{mp:>10}{fu:>8}"
                     f"{c['ms'] / n:10.0f}{note}")
    print("\n" + "\n".join(lines))
    with open(LOG, "a") as f:
        f.write("\n".join(lines) + "\n\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", action="store_true", help="skip recording; evaluate the saved clips")
    ap.add_argument("--hand", choices=["left", "right"], default="right", help="the hand you use in the tests")
    ap.add_argument("--step", type=int, default=2, help="use every Nth saved frame (2 = about 15 fps)")
    ap.add_argument("--no-enhance", action="store_true", help="turn off brightness/contrast correction")
    ap.add_argument("--no-yolo", action="store_true", help="skip YOLO (and the fused shape column)")
    args = ap.parse_args()
    if args.no_enhance:
        hands_mod.ENHANCE = False
    if not args.replay:
        record()
    evaluate(args)


if __name__ == "__main__":
    main()
