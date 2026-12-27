import math
import os
import joblib
import numpy as np

# ---------------- steering: tilt of the right hand ----------------
ROLL_DEADZONE = 6.0    # degrees of tilt ignored around centre
ROLL_MAX = 40.0        # degrees of tilt for full lock (lower = less wrist travel)
ROLL_EXPO = 1.5        # >1 = gentle near centre


def hand_roll(hand):
    """Tilt in degrees: 0 = fingers straight up, + = tilted right."""
    v = hand[9, :2] - hand[0, :2]                 # wrist -> middle finger base
    return math.degrees(math.atan2(v[0], -v[1]))


def roll_to_steer(roll):
    mag = abs(roll)
    if mag < ROLL_DEADZONE:
        return 0.0
    value = (min(mag, ROLL_MAX) - ROLL_DEADZONE) / (ROLL_MAX - ROLL_DEADZONE)
    return math.copysign(value ** ROLL_EXPO, roll)


class AngleKalman:
    """Constant-velocity Kalman filter on the tilt angle (degrees). Smooths jitter and estimates how
    fast the tilt is changing (self.x[1], degrees/second). q: how fast the tilt can change; r: noise."""

    def __init__(self, q=2e5, r=4.0):
        self.q, self.r = q, r
        self.reset()

    def reset(self):
        self.x, self.P, self.ready = np.zeros(2), np.eye(2) * 100.0, False

    def update(self, z, dt):
        if not self.ready:
            self.x[:] = (z, 0.0)
            self.ready = True
            return z
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
        self.x = F @ self.x                                   # predict
        self.P = F @ self.P @ F.T + Q
        K = self.P[:, 0] / (self.P[0, 0] + self.r)            # update
        self.x = self.x + K * (z - self.x[0])
        self.P = self.P - np.outer(K, self.P[0, :])
        return float(self.x[0])


class Ramp:
    """Moves toward a target at a limited speed, so pedals feel analog."""

    def __init__(self, up=5.0, down=10.0):
        self.up, self.down, self.v = up, down, 0.0

    def update(self, target, dt):
        step = (self.up if target > self.v else self.down) * dt
        self.v = min(target, self.v + step) if target > self.v else max(target, self.v - step)
        return self.v


# ---------------- hand shape ----------------
LABELS = ["open", "fist", "pinch", "thumb", "point"]
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "gesture_clf.joblib")
N_FEATURES = 60
FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]      # (tip, pip) for index..pinky


def hand_features(hand, is_left):
    """60 features that ignore position, size, rotation in ALL directions, and which hand it is.
    Landmarks are re-expressed in a frame attached to the palm."""
    p = hand.astype(np.float64).copy()
    p -= p[0]                                         # wrist at origin
    if is_left:
        p[:, 0] *= -1                                 # mirror so both hands look alike
    p /= np.linalg.norm(p[9]) + 1e-9                  # size: wrist -> middle finger base = 1
    y = p[9] / (np.linalg.norm(p[9]) + 1e-9)          # palm "up": wrist -> middle finger base
    x = p[17] - p[5]                                  # across the palm: index base -> pinky base
    x = x - x.dot(y) * y
    x /= np.linalg.norm(x) + 1e-9
    z = np.cross(x, y)                                # palm normal
    return (p @ np.stack([x, y, z]).T)[1:].flatten()


def hand_is_open(hand, min_fingers=4):
    """Simple rule, used only until a trained model exists."""
    wrist = hand[0, :2]
    n = sum(np.linalg.norm(hand[t, :2] - wrist) > 1.1 * np.linalg.norm(hand[p, :2] - wrist)
            for t, p in FINGERS)
    return n >= min_fingers


class GestureClassifier:
    def __init__(self, path=MODEL_PATH):
        self.model = joblib.load(path) if os.path.exists(path) else None
        if self.model is not None and getattr(self.model, "n_features_in_", N_FEATURES) != N_FEATURES:
            print("Old gesture model (different features): retrain with tools/train.py")
            self.model = None

    @property
    def ready(self):
        return self.model is not None

    def predict_conf(self, hand, is_left):
        """(label, confidence) for one hand."""
        if self.model is None:
            return ("open" if hand_is_open(hand) else "fist"), 0.8
        p = self.model.predict_proba(hand_features(hand, is_left).reshape(1, -1))[0]
        i = int(p.argmax())
        return str(self.model.classes_[i]), float(p[i])


class TimeDebounce:
    """A label must be seen continuously for `hold` seconds before it takes effect."""

    def __init__(self, hold=0.12):
        self.hold, self.cur, self.cand, self.since = hold, "none", "none", 0.0

    def update(self, label, now):
        if label == self.cur:
            self.cand = label
        elif label != self.cand:
            self.cand, self.since = label, now
        elif now - self.since >= self.hold:
            self.cur = label
        return self.cur


class Trigger:
    """Fires once after the condition has held for `hold` seconds, as a short button pulse.
    Re-arms when the condition goes false."""

    def __init__(self, hold=0.3, pulse=0.15):
        self.hold, self.pulse = hold, pulse
        self.since, self.fire_at, self.armed = None, -1e9, True

    def update(self, cond, now):
        if not cond:
            self.since, self.armed = None, True
        else:
            if self.since is None:
                self.since = now
            if self.armed and now - self.since >= self.hold:
                self.fire_at, self.armed = now, False
        return now - self.fire_at < self.pulse


# ---------------- which hand is which, and fusion with YOLO ----------------
def assign_hands(hands, width):
    """(steering hand, action hand). Right side of the image steers, left side acts."""
    if not hands:
        return None, None
    hs = sorted(hands, key=lambda h: h[0, 0])
    if len(hs) >= 2:
        return hs[-1], hs[0]
    h = hs[0]
    return (h, None) if h[0, 0] > width / 2 else (None, h)


def pick_yolo(dets, hand, width, side="left"):
    """The YOLO detection that belongs to `hand` as (label, conf), or None. If the tracker lost the
    hand (hand is None) any detection on that `side` of the image counts."""
    best = None
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if hand is not None:
            px1, py1 = hand[:, :2].min(0)
            px2, py2 = hand[:, :2].max(0)
            m = 0.3 * max(px2 - px1, py2 - py1)
            ok = (px1 - m <= cx <= px2 + m) and (py1 - m <= cy <= py2 + m)
        else:
            ok = cx < width / 2 if side == "left" else cx >= width / 2
        if ok and (best is None or d["conf"] > best["conf"]):
            best = d
    return (best["label"], best["conf"]) if best else None


def fuse(mp, yolo, mp_ok=0.6, yolo_ok=0.8):
    """MediaPipe + classifier leads. YOLO steps in only when MediaPipe is unsure (or lost the hand)
    and YOLO itself is confident. mp, yolo: (label, conf) or None. Returns a label or "none"."""
    if mp and mp[1] >= mp_ok:
        return mp[0]
    if yolo and yolo[1] >= yolo_ok:
        return yolo[0]
    return "none"
