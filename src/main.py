"""Gesture-controlled SuperTuxKart. Run from the project root:  python src/main.py  (add --dry to test)."""
import argparse
import time
import cv2
from camera import Camera
from hands import HandTracker
from gestures import (hand_roll, AngleKalman, GestureClassifier, TimeDebounce, Trigger,
                      assign_hands, pick_yolo, fuse)
from controller import Controller

CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),
               (9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]
AUTO_GAS = True      # the kart accelerates by itself while the steering hand is visible
GRACE = 0.25         # seconds a briefly lost steering hand is "remembered"
NEAR_MIN = 0.40      # (--depth only) hands with depth nearness below this are rejected
HELP = ["STEER       tilt right hand", "GO          automatic", "BRAKE/REV   left fist",
        "NITRO       left thumbs-up", "ITEM        left pinch", "LOOK BACK   left point",
        "DRIFT       right fist", "RESCUE      right pinch", "PAUSE       right point",
        "(h = hide this list)"]


def draw_hand(frame, hand, color):
    pts = hand[:, :2].astype(int)
    for a, b in CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, 2)
    for p in pts:
        cv2.circle(frame, tuple(p), 3, (0, 255, 255), -1)


def draw_bar(frame, x, y, w, h, value, label, centered=False):
    cv2.rectangle(frame, (x, y), (x + w, y + h), (200, 200, 200), 1)
    if centered:
        mid = x + w // 2
        cv2.line(frame, (mid, y), (mid, y + h), (200, 200, 200), 1)
        cv2.rectangle(frame, (mid, y + 2), (mid + int(value * w / 2), y + h - 2), (0, 255, 0), -1)
    else:
        cv2.rectangle(frame, (x, y + 2), (x + int(value * w), y + h - 2), (0, 255, 0), -1)
    cv2.putText(frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry", action="store_true", help="don't create the virtual gamepad")
    parser.add_argument("--no-yolo", action="store_true", help="MediaPipe only (no YOLO fallback)")
    parser.add_argument("--depth", action="store_true", help="add depth gating of far-away detections")
    args = parser.parse_args()

    cam, tracker, clf = Camera(), HandTracker(num_hands=2), GestureClassifier()
    print("Gesture model loaded." if clf.ready else "No gesture model: using simple open/fist rules.")
    yolo = depth = None
    if not args.no_yolo:
        try:
            from extras import YoloShapes
            yolo = YoloShapes()
            print("YOLO fallback on, backend:", yolo.backend)
        except Exception as e:
            print("YOLO disabled:", e)
    if args.depth:
        try:
            from extras import MonocularDepth
            depth = MonocularDepth()
        except Exception as e:
            print("Depth disabled:", e)
    ctl, kal = Controller(dry=args.dry), AngleKalman()
    deb_l, deb_r = TimeDebounce(0.12), TimeDebounce(0.12)
    trig_rescue, trig_pause = Trigger(0.3), Trigger(0.3)

    t0 = prev = time.time()
    last_stamp, fps, last_seen, show_help = -1, 15.0, 0.0, True
    try:
        while True:
            frame, stamp = cam.read()
            if frame is None or stamp == last_stamp:
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                time.sleep(0.002)
                continue
            last_stamp = stamp

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            now = time.time()
            dt, prev = min(max(now - prev, 1e-3), 0.2), now
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

            # --- perception on the clean frame (nothing is drawn on it yet) ---
            if yolo is not None or depth is not None:
                clean = frame.copy()                         # read-only copy for the background threads
                for t in (yolo, depth):
                    if t is not None:
                        t.submit(clean)
            kept, rejected = [], []                          # (hand, nearness)
            for hd in tracker.detect(frame, int((now - t0) * 1000)):
                n = depth.nearness(hd, w, h) if depth is not None else None
                (kept if (n is None or n >= NEAR_MIN) else rejected).append((hd, n))
            steer_hand, act_hand = assign_hands([hd for hd, _ in kept], w)
            dets = yolo.latest() if yolo is not None else []

            # --- steering: right hand tilt (the control thread extrapolates between frames) ---
            gas, brake, buttons, roll, roll_f = 0.0, 0.0, set(), 0.0, 0.0
            if steer_hand is not None:
                roll = hand_roll(steer_hand)
                roll_f = kal.update(roll, dt)
                ctl.update(tracking=True, angle=roll_f, rate=float(kal.x[1]), t=now)
                gas = 1.0 if AUTO_GAS else 0.0
                last_seen = now
            elif now - last_seen < GRACE:                    # brief dropout: hold steering and gas
                gas = 1.0 if AUTO_GAS else 0.0
            else:
                kal.reset()
                ctl.update(tracking=False)

            # --- left hand shape: MediaPipe leads, YOLO steps in when MediaPipe is unsure ---
            mp_l = clf.predict_conf(act_hand, True) if act_hand is not None else None
            y_l = pick_yolo(dets, act_hand, w, "left") if yolo is not None else None
            label = deb_l.update(fuse(mp_l, y_l), now)

            # --- right hand shape (it also steers, so be stricter) ---
            r_raw = "none"
            if steer_hand is not None:
                mp_r = clf.predict_conf(steer_hand, False)
                y_r = pick_yolo(dets, steer_hand, w) if yolo is not None else None
                r_raw = fuse(mp_r, y_r, mp_ok=0.75)
            r_label = deb_r.update(r_raw, now)

            # --- gestures -> controls ---
            if label == "fist":                              # squeeze to stop / reverse
                brake, gas = 1.0, 0.0
            elif label == "thumb":                           # thumbs-up = boost
                buttons.add("nitro")
            elif label == "pinch":                           # pinch = throw the item
                buttons.add("fire")
            elif label == "point":                           # point behind you
                buttons.add("back")
            if r_label == "fist":                            # grip tight = slide
                buttons.add("skid")
            if trig_rescue.update(r_label == "pinch", now):  # pinch = pick the kart up
                buttons.add("rescue")
            if trig_pause.update(r_label == "point", now):   # point = pause
                buttons.add("pause")
            ctl.update(gas=gas, brake=brake, buttons=frozenset(buttons))
            steer, throttle, brake_out = ctl.out

            # --- drawing (after all perception) ---
            if steer_hand is not None:
                draw_hand(frame, steer_hand, (255, 200, 0))
            if act_hand is not None:
                draw_hand(frame, act_hand, (200, 100, 255))
            for hd, n in rejected:
                cv2.circle(frame, (int(hd[0, 0]), int(hd[0, 1])), 8, (0, 0, 255), 2)
            if depth is not None:
                img = depth.preview()
                if img is not None:
                    frame[5:125, w - 165:w - 5] = cv2.resize(img, (160, 120))
            msg = f"tilt {roll_f:+.0f} deg   left: {label}   right: {r_label}" \
                  if steer_hand is not None else "Show your RIGHT hand to steer and drive"
            cv2.putText(frame, msg, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255) if steer_hand is not None else (0, 0, 255), 2)
            if show_help:
                for i, line in enumerate(HELP):
                    cv2.putText(frame, line, (10, 95 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (220, 220, 220), 1)
            draw_bar(frame, 10, h - 80, 300, 18, steer, "steer", centered=True)
            draw_bar(frame, 10, h - 40, 140, 18, throttle, "throttle")
            draw_bar(frame, 170, h - 40, 140, 18, brake_out, "brake")
            cv2.putText(frame, "buttons: " + (", ".join(sorted(buttons)) or "-"), (330, h - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            stats = f"{fps:.0f} FPS" + (f"   yolo {yolo.ms:.0f} ms" if yolo else "") \
                    + (f"   depth {depth.ms:.0f} ms" if depth else "")
            cv2.putText(frame, stats, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("gesture-racer", frame)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("h"):
                show_help = not show_help
    finally:
        ctl.close()
        for t in (yolo, depth):
            if t is not None:
                t.close()
        tracker.close()
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
