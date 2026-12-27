import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "hand_landmarker.task")
MIN_HAND_PX = 50      # anything smaller than this is not a hand held up to the camera
ENHANCE = True        # auto brightness + CLAHE contrast: measurably helps (see tools/evaluate.py)


class HandTracker:
    """MediaPipe hand landmarks with lighting correction and a minimum-size filter."""

    def __init__(self, model_path=MODEL_PATH, num_hands=2):
        self.landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO, num_hands=num_hands))
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._last_ts = -1

    def _to_rgb(self, bgr):
        if not ENHANCE:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        l, a, b = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB))
        mean = float(np.clip(l.mean() / 255.0, 0.004, 0.99))
        gamma = float(np.clip(np.log(0.5) / np.log(mean), 0.45, 1.8))   # pull average brightness to mid-grey
        if abs(gamma - 1.0) > 0.12:
            l = cv2.LUT(l, (255.0 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8))
        l = self.clahe.apply(l)                                          # local contrast, colour untouched
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)

    def detect(self, frame_bgr, ts_ms):
        """Hands as (21, 3) arrays: x, y in pixels, z in the same pixel scale (relative to the wrist)."""
        h, w = frame_bgr.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=self._to_rgb(frame_bgr))
        ts_ms = max(ts_ms, self._last_ts + 1)               # timestamps must strictly increase
        self._last_ts = ts_ms
        result = self.landmarker.detect_for_video(image, ts_ms)
        hands = []
        for lm in result.hand_landmarks:
            pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lm], dtype=np.float32)
            if max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) >= MIN_HAND_PX:
                hands.append(pts)
        return hands

    def close(self):
        self.landmarker.close()
