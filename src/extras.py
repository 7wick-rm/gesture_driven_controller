"""Optional neural helpers that run in background threads:
   YoloShapes     - fine-tuned YOLO11n hand-shape detector (ONNX), a second opinion for the classifier
   MonocularDepth - MiDaS v2.1 small relative depth, used to reject far-away false detections"""
import os
import threading
import time
import cv2
import numpy as np

MODELS = os.path.join(os.path.dirname(__file__), "..", "models")
YOLO_MODEL = os.path.join(MODELS, "gestures_yolo.onnx")
DEPTH_MODEL = os.path.join(MODELS, "midas_small.onnx")
YOLO_NAMES = ["open", "fist", "pinch", "thumb"]       # class order the YOLO model was trained with


def _load(path, threads=None):
    """(onnxruntime session, None) or, if that is missing or blocked by Windows, (None, OpenCV net)."""
    try:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        return ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"]), None
    except Exception:
        return None, cv2.dnn.readNetFromONNX(path)


def _run(sess, net, inp, blob):
    if sess is not None:
        return sess.run(None, {inp: blob})[0]
    net.setInput(blob)
    return net.forward()


class _Worker:
    """Runs fn(frame) on the newest submitted frame in a background thread."""

    def __init__(self, fn, default=None, pause=0.0):
        self.fn, self.pause = fn, pause
        self.lock, self.event = threading.Lock(), threading.Event()
        self.frame, self.result, self.ms, self.running = None, default, 0.0, True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, frame):
        with self.lock:
            self.frame = frame
        self.event.set()

    def latest(self):
        with self.lock:
            return self.result

    def _loop(self):
        while self.running:
            self.event.wait(0.5)
            self.event.clear()
            with self.lock:
                f, self.frame = self.frame, None
            if f is None:
                continue
            a = time.perf_counter()
            try:
                res = self.fn(f)
            except Exception as e:
                print("background worker stopped:", e)
                return
            with self.lock:
                self.result = res
                self.ms = 0.9 * self.ms + 0.1 * (time.perf_counter() - a) * 1000
            if self.pause:
                time.sleep(self.pause)

    def close(self):
        self.running = False
        self.event.set()


class YoloShapes:
    def __init__(self, path=YOLO_MODEL, imgsz=320, conf=0.45, iou=0.5):
        self.s, self.conf, self.iou = imgsz, conf, iou
        self.sess, self.net = _load(path, threads=2)         # leave cores for MediaPipe
        self.inp = self.sess.get_inputs()[0].name if self.sess is not None else None
        self.backend = "onnxruntime" if self.sess is not None else "opencv-dnn"
        self._bg = None

    def detect(self, frame):
        """Synchronous. Returns [{"label", "conf", "box": (x1, y1, x2, y2)}] in frame pixels."""
        h, w = frame.shape[:2]
        s = self.s
        r = min(s / h, s / w)                              # letterbox: keep aspect ratio, pad with grey
        nh, nw = int(round(h * r)), int(round(w * r))
        top, left = (s - nh) // 2, (s - nw) // 2
        canvas = np.full((s, s, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (s, s), swapRB=True)
        pred = _run(self.sess, self.net, self.inp, blob)[0].T      # (anchors, 4 + classes)
        scores = pred[:, 4:]
        cls, conf = scores.argmax(1), scores.max(1)
        keep = conf >= self.conf
        pred, cls, conf = pred[keep], cls[keep], conf[keep]
        if len(pred) == 0:
            return []
        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        x, y = (cx - bw / 2 - left) / r, (cy - bh / 2 - top) / r   # back to frame pixels
        ww, hh = bw / r, bh / r
        idx = cv2.dnn.NMSBoxes(np.stack([x, y, ww, hh], 1).tolist(), conf.tolist(), self.conf, self.iou)
        return [{"label": YOLO_NAMES[int(cls[i])], "conf": float(conf[i]),
                 "box": (int(x[i]), int(y[i]), int(x[i] + ww[i]), int(y[i] + hh[i]))}
                for i in np.array(idx).flatten()]

    def submit(self, frame):
        if self._bg is None:
            self._bg = _Worker(self.detect, default=[])
        self._bg.submit(frame)

    def latest(self):
        return self._bg.latest() if self._bg else []

    @property
    def ms(self):
        return self._bg.ms if self._bg else 0.0

    def close(self):
        if self._bg:
            self._bg.close()


class MonocularDepth:
    """Relative depth, 0 = far ... 1 = near, normalised per frame. A few updates per second."""

    def __init__(self, path=DEPTH_MODEL, pause=0.15):
        self.sess, self.net = _load(path)
        self.inp = self.sess.get_inputs()[0].name if self.sess is not None else None
        self._bg = _Worker(self._estimate, pause=pause)

    def _estimate(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (256, 256), swapRB=True)
        d = np.squeeze(_run(self.sess, self.net, self.inp, blob)).astype(np.float32)
        return (d - d.min()) / (d.max() - d.min() + 1e-6)

    def submit(self, frame):
        self._bg.submit(frame)

    def nearness(self, hand, w, h):
        """How near the hand region is, 0 (far) to 1 (nearest thing in view). None if no depth yet."""
        d = self._bg.latest()
        if d is None:
            return None
        x1, y1 = hand[:, :2].min(0)
        x2, y2 = hand[:, :2].max(0)
        sx, sy = d.shape[1] / w, d.shape[0] / h
        patch = d[max(0, int(y1 * sy)):min(d.shape[0], int(y2 * sy) + 1),
                  max(0, int(x1 * sx)):min(d.shape[1], int(x2 * sx) + 1)]
        return float(np.percentile(patch, 75)) if patch.size else None   # robust if the hand moved

    def preview(self):
        """Small colour picture of the depth map for the display, or None."""
        d = self._bg.latest()
        return None if d is None else cv2.applyColorMap((d * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

    @property
    def ms(self):
        return self._bg.ms

    def close(self):
        self._bg.close()
