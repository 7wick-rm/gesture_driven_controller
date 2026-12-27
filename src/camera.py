import os
import threading
import time
import cv2

EXPOSURE = None   # e.g. -6 = short exposure: less motion blur and delay (needs good light). None = automatic


class Camera:
    """Reads frames in a background thread so the main loop always gets the newest one."""

    def __init__(self, index=0, width=640, height=480, fps=30):
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if EXPOSURE is not None:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)    # 0.25 = manual mode on DirectShow
            self.cap.set(cv2.CAP_PROP_EXPOSURE, EXPOSURE)     # log2 seconds: -5 = 31 ms, -6 = 16 ms
        self.lock = threading.Lock()
        self.frame, self.stamp, self.running = None, 0, True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self.lock:
                self.frame, self.stamp = f, self.stamp + 1

    def read(self):
        """(newest frame or None, frame counter)."""
        with self.lock:
            return self.frame, self.stamp

    def next(self, last_stamp):
        """Block until a frame newer than `last_stamp` exists. Returns (frame, stamp)."""
        while True:
            frame, stamp = self.read()
            if frame is not None and stamp != last_stamp:
                return frame, stamp
            time.sleep(0.002)

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()
