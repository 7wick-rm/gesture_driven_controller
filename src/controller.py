import math
import threading
import time
from gestures import roll_to_steer, Ramp

LOOKAHEAD = 0.06     # seconds steering is projected ahead, to offset camera + processing delay
MAX_AGE = 0.15       # never extrapolate more than this past the last measurement


class Controller:
    """Sends controls to a virtual Xbox pad at 120 Hz from its own thread. The vision loop only
    updates targets; between camera frames the steering is extrapolated from the tilt velocity."""

    def __init__(self, dry=False, rate=120):
        self.dry, self.period = dry, 1.0 / rate
        self.pad, self.map, self.held = None, {}, set()
        if not dry:
            import vgamepad as vg
            B = vg.XUSB_BUTTON
            self.pad = vg.VX360Gamepad()
            self.map = {"nitro": B.XUSB_GAMEPAD_LEFT_SHOULDER, "skid": B.XUSB_GAMEPAD_RIGHT_SHOULDER,
                        "fire": B.XUSB_GAMEPAD_B, "back": B.XUSB_GAMEPAD_A,
                        "rescue": B.XUSB_GAMEPAD_BACK, "pause": B.XUSB_GAMEPAD_START}
        self.lock = threading.Lock()
        self.target = dict(tracking=False, angle=0.0, rate=0.0, t=0.0, gas=0.0, brake=0.0,
                           buttons=frozenset())
        self.out = (0.0, 0.0, 0.0)               # steer, throttle, brake as last sent
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def update(self, **kw):
        with self.lock:
            self.target.update(kw)

    def _send(self, steer, throttle, brake, buttons):
        if self.pad is None:
            return
        self.pad.left_joystick_float(x_value_float=float(steer), y_value_float=0.0)
        self.pad.right_trigger_float(value_float=float(throttle))
        self.pad.left_trigger_float(value_float=float(brake))
        for b in buttons - self.held:
            self.pad.press_button(button=self.map[b])
        for b in self.held - buttons:
            self.pad.release_button(button=self.map[b])
        self.held = set(buttons)
        self.pad.update()

    def _loop(self):
        steer, gas_r, brake_r = 0.0, Ramp(5.0, 12.0), Ramp(8.0, 12.0)
        prev = time.time()
        while self.running:
            time.sleep(self.period)
            now = time.time()
            dt, prev = max(now - prev, 1e-3), now
            with self.lock:
                s = dict(self.target)
            if s["tracking"]:
                angle = s["angle"] + s["rate"] * (min(now - s["t"], MAX_AGE) + LOOKAHEAD)
                goal, tau = roll_to_steer(angle), 0.03
            else:
                goal, tau = 0.0, 0.08                      # relax back to centre
            steer += (1.0 - math.exp(-dt / tau)) * (goal - steer)
            throttle, brake = gas_r.update(s["gas"], dt), brake_r.update(s["brake"], dt)
            self.out = (steer, throttle, brake)
            self._send(steer, throttle, brake, set(s["buttons"]))

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self._send(0.0, 0.0, 0.0, set())
