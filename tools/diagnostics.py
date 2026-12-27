"""Hardware checks.
   python tools/diagnostics.py camera    live view with FPS (q quits)
   python tools/diagnostics.py fps       which camera backend / format / resolution is fastest
   python tools/diagnostics.py pad       sweep a virtual Xbox pad; open joy.cpl to watch it (Ctrl+C quits)"""
import argparse
import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import cv2


def camera():
    from camera import Camera
    cam, last, n, t0 = Camera(), -1, 0, time.time()
    while True:
        frame, last = cam.next(last)
        frame = cv2.flip(frame, 1)
        n += 1
        cv2.putText(frame, f"{n / (time.time() - t0):.1f} FPS", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("camera", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cam.close(); cv2.destroyAllWindows()


def fps():
    def test(name, backend, fourcc, w, h, seconds=3):
        cap = cv2.VideoCapture(0, backend)
        if not cap.isOpened():
            print(f"{name:6}{fourcc or 'default':9}{w}x{h}: could not open")
            return
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, 30)
        for _ in range(5):
            cap.read()                                   # warm up
        n, t0 = 0, time.time()
        while time.time() - t0 < seconds:
            ok, _ = cap.read()
            n += int(ok)
        print(f"{name:6}{fourcc or 'default':9}{w}x{h}: {n / (time.time() - t0):5.1f} fps")
        cap.release()

    for name, be in (("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)):
        for fourcc in ("MJPG", "YUY2", None):
            for w, h in ((640, 480), (1280, 720)):
                test(name, be, fourcc, w, h)


def pad():
    import vgamepad as vg
    gp = vg.VX360Gamepad()
    print("Virtual pad created. Open joy.cpl now. Ctrl+C to quit.")
    try:
        t = 0.0
        while True:
            x = abs((t % 4) - 2) - 1                     # triangle wave between -1 and 1
            gp.left_joystick_float(x_value_float=x, y_value_float=0.0)
            gp.right_trigger_float(value_float=0.5)
            gp.update()
            time.sleep(0.03)
            t += 0.03
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["camera", "fps", "pad"])
    {"camera": camera, "fps": fps, "pad": pad}[ap.parse_args().check]()
