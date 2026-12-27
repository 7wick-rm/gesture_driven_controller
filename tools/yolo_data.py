"""Build a YOLO training set for hand shapes, using MediaPipe's landmarks as the labeller.
   python tools/yolo_data.py capture     record images + boxes (keys 1-5 = shapes, b = background, 0 = pause)
   python tools/yolo_data.py package     split by recording segment and zip for Google Colab"""
import argparse
import glob
import os
import shutil
import sys
import time
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import cv2
from camera import Camera
from hands import HandTracker
from gestures import LABELS

BASE = os.path.join(os.path.dirname(__file__), "..", "data")
RAW, OUT = os.path.join(BASE, "yolo_raw"), os.path.join(BASE, "yolo")
PAD, EVERY = 0.15, 3          # box padding, and save every 3rd frame (skips near-duplicates)


def capture():
    os.makedirs(f"{RAW}/images", exist_ok=True)
    os.makedirs(f"{RAW}/labels", exist_ok=True)
    keys = {ord(str(i + 1)): i for i in range(len(LABELS))}
    cam, tracker = Camera(), HandTracker(num_hands=1)
    run_id, seg, cls, n, last = int(time.time()), 0, None, 0, -1   # cls: None paused, -1 background, 0.. shape
    counts, bg_count, t0 = [0] * len(LABELS), 0, time.time()

    while True:
        frame, last = cam.next(last)
        frame = cv2.flip(frame, 1)                       # same mirrored view the game uses
        h, w = frame.shape[:2]
        hands = tracker.detect(frame, int((time.time() - t0) * 1000))
        box = None
        if len(hands) == 1:
            pts = hands[0][:, :2]
            x1, y1 = pts.min(0)
            x2, y2 = pts.max(0)
            pad = PAD * max(x2 - x1, y2 - y1)
            box = (max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad))

        if cls is not None:
            n += 1
            if n % EVERY == 0:
                if cls >= 0 and box is not None:
                    name = f"{LABELS[cls]}_{run_id}_{seg}_{n}"
                    cv2.imwrite(f"{RAW}/images/{name}.jpg", frame)
                    bx1, by1, bx2, by2 = box
                    with open(f"{RAW}/labels/{name}.txt", "w") as f:
                        f.write(f"{cls} {(bx1+bx2)/2/w:.6f} {(by1+by2)/2/h:.6f} "
                                f"{(bx2-bx1)/w:.6f} {(by2-by1)/h:.6f}\n")
                    counts[cls] += 1
                elif cls == -1 and not hands:            # background: no hand, empty label file
                    name = f"bg_{run_id}_{seg}_{n}"
                    cv2.imwrite(f"{RAW}/images/{name}.jpg", frame)
                    open(f"{RAW}/labels/{name}.txt", "w").close()
                    bg_count += 1

        view = frame.copy()
        if box is not None:
            cv2.rectangle(view, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 2)
        state = "paused" if cls is None else ("background" if cls == -1 else LABELS[cls])
        cv2.putText(view, f"[{state}]  1-{len(LABELS)} shapes, b = background (no hands), 0 = pause, q = quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(view, "  ".join(f"{LABELS[i]}={counts[i]}" for i in range(len(LABELS))) + f"  bg={bg_count}",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("capture", view)

        k = cv2.waitKey(1) & 0xFF
        if k in keys:
            cls, seg = keys[k], seg + 1
        elif k == ord("b"):
            cls, seg = -1, seg + 1
        elif k == ord("0"):
            cls = None
        elif k in (ord("q"), 27):
            break
    tracker.close(); cam.close(); cv2.destroyAllWindows()


def package():
    shutil.rmtree(OUT, ignore_errors=True)
    for split in ("train", "val"):
        os.makedirs(f"{OUT}/images/{split}")
        os.makedirs(f"{OUT}/labels/{split}")
    segs = defaultdict(set)                              # shape name -> set of "run_segment"
    for p in glob.glob(f"{RAW}/images/*.jpg"):
        label, run, seg, _ = os.path.basename(p)[:-4].split("_")
        segs[label].add(f"{run}_{seg}")
    val = set()
    for label, s in segs.items():
        s = sorted(s)
        chosen = s[3::4] or s[-1:]                       # every 4th segment goes to validation
        val |= {(label, x) for x in chosen}
        print(f"{label}: {len(s)} segments, {len(chosen)} in validation")
    for p in glob.glob(f"{RAW}/images/*.jpg"):
        stem = os.path.basename(p)[:-4]
        label, run, seg, _ = stem.split("_")
        split = "val" if (label, f"{run}_{seg}") in val else "train"
        shutil.copy(p, f"{OUT}/images/{split}/{stem}.jpg")
        shutil.copy(f"{RAW}/labels/{stem}.txt", f"{OUT}/labels/{split}/{stem}.txt")
    shutil.make_archive(OUT, "zip", OUT)
    print("created", OUT + ".zip")
    print("class names for the Colab data.yaml:", {i: n for i, n in enumerate(LABELS)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["capture", "package"])
    {"capture": capture, "package": package}[ap.parse_args().command]()
