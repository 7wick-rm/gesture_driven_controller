# Gesture Racer

Play SuperTuxKart with your hands and a laptop webcam. One hand steers by tilting, the other hand
(and a few shapes of the steering hand) press the rest of the game's controls through a virtual
Xbox gamepad. Built to learn practical computer vision: OpenCV, MediaPipe, YOLO, monocular depth,
Kalman filtering and sensor-fusion ideas, all in one working project.

## Controls

| Game control | Gesture |
|---|---|
| Steer | tilt the **right** hand, like turning a dial |
| Accelerate | automatic while the steering hand is visible |
| Brake / reverse | **left** fist |
| Nitro | **left** thumbs-up |
| Fire item | **left** pinch |
| Look back | **left** point |
| Skid / drift | **right** fist |
| Rescue | **right** pinch |
| Pause | **right** point |

Left open hand (or out of view) = rest. Keep the right hand on the right half of the image and the
left hand on the left half. Press `h` in the window to hide the on-screen cheat sheet.

## Setup (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Also needed:
* the **ViGEmBus** driver (the `vgamepad` installer offers it) for the virtual gamepad
* `models/hand_landmarker.task`, the MediaPipe hand model:
  `Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile models\hand_landmarker.task`
* optional: `models/gestures_yolo.onnx` (YOLO fallback) and `models/midas_small.onnx` (depth gating)

In SuperTuxKart (Options > Controls, Xbox 360 pad) bind: steer = left stick, accelerate = right
trigger, brake/reverse = left trigger, fire = B, nitro = left shoulder, skidding = right shoulder,
look back = A, rescue = Back, pause = Start.

## Run

```powershell
python src/main.py --dry         # test with the camera only (no virtual pad)
python src/main.py               # play: start this first, then the game
python src/main.py --no-yolo     # MediaPipe only
python src/main.py --depth       # also reject far-away detections using monocular depth
```
`q` or Esc quits. Click the game window to play; quit from the terminal with Ctrl+C.

## How it works

```
webcam thread -> MediaPipe hands (+ brightness/contrast correction) -> two hands
   right hand: tilt -> Kalman filter -> angle + velocity ----\
   both hands: landmarks -> palm-frame features -> classifier -> shape
                                  YOLO (background) fills in when the classifier is unsure
   shapes -> debounce -> buttons                              \--> control thread, 120 Hz:
                                                                   extrapolates steering between
                                                                   camera frames -> virtual Xbox pad
```
* **Rotation-proof shapes**: landmarks are re-expressed in a frame attached to the palm, so a shape
  looks the same however the hand is turned, near or far, left or right hand.
* **YOLO fallback**: MediaPipe + classifier decide; YOLO is used only when the classifier's
  confidence is below 0.6 (0.75 for the steering hand) and YOLO's is at least 0.8.
* **Latency**: the control thread runs at 120 Hz and projects the steering ahead from the tilt
  velocity, so the game sees smooth input even though vision runs at about 15 frames per second.

## Project layout

```
src/
  main.py         game loop and the gesture -> control mapping
  camera.py       threaded webcam capture (newest frame only)
  hands.py        MediaPipe hand tracker, lighting correction, size filter
  gestures.py     steering maths, Kalman filter, shape classifier, debounce, fusion rules
  controller.py   120 Hz virtual Xbox pad thread
  extras.py       optional neural helpers: YOLO shape detector, monocular depth (MiDaS)
tools/
  record_shapes.py   guided recording of hand-shape data   (python tools/record_shapes.py --hand right)
  train.py           train the shape classifier             (python tools/train.py)
  evaluate.py        record / replay robustness test        (python tools/evaluate.py)
  yolo_data.py       build a YOLO dataset                   (python tools/yolo_data.py capture | package)
  diagnostics.py     camera / FPS / virtual-pad checks      (python tools/diagnostics.py camera | fps | pad)
models/   hand_landmarker.task, gesture_clf.joblib, gestures_yolo.onnx, midas_small.onnx
data/     gestures.csv (raw landmarks), clips/ (evaluation clips), yolo_raw/ (YOLO images + labels)
```

## Retraining

1. **Shapes** (about 6 minutes per hand): `python tools/record_shapes.py --hand right`, then `--hand left`;
   add `--quick` after dimming the light. Then `python tools/train.py`. The CSV stores raw landmarks,
   so you can change the features in `gestures.py` and retrain without re-recording.
2. **YOLO** (optional): `python tools/yolo_data.py capture`, then `package`. Upload `data/yolo.zip` to
   Google Colab, fine-tune `yolo11n.pt` at `imgsz=320`, export ONNX, save as `models/gestures_yolo.onnx`.
   If you change the classes, update `YOLO_NAMES` in `src/extras.py`. The shipped model knows four shapes
   (not `point`), so `point` is always recognised by the classifier alone.
3. **Check**: `python tools/evaluate.py` records 16 situations once; `--replay` re-scores the same clips
   with other settings (`--no-yolo`, `--no-enhance`) so changes are compared on identical frames.

## Tuning

| What | Where |
|---|---|
| Steering range, dead zone, response curve | `ROLL_MAX`, `ROLL_DEADZONE`, `ROLL_EXPO` in `gestures.py` |
| Steering smoothing / responsiveness | `AngleKalman(q, r)` in `gestures.py`, `LOOKAHEAD` in `controller.py` |
| Hold time before a gesture counts | `TimeDebounce(...)`, `Trigger(...)` in `main.py` |
| Motion blur and camera delay | `EXPOSURE` in `camera.py` (try -6 with a lamp in front of you) |
| Manual throttle instead of auto-gas | `AUTO_GAS` in `main.py` |

## Measured robustness (own hand, one room, `tools/evaluate.py`)

Hand found in 97-100% of frames in nearly all poses (open, fist, pinch, thumb, far, sideways, rotated,
dim, backlit), 0% phantom detections with hands down. Brightness/contrast correction raised upside-down
detection from 21% to 61% and was kept. YOLO-seeded hand recovery and rotated retries gave no
measurable gain and were removed.

Known limits: hands held upside down are found only about 60% of the time, fingers pointing straight
at the lens classify poorly (the palm is not visible), and heavy motion blur in dim rooms hurts every
landmark model. Real RGB-D cameras are not used (no hardware); `MonocularDepth` in `extras.py` has the
same `nearness()` interface a RealSense-based depth source would need.
