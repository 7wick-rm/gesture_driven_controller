"""Train the hand-shape classifier from data/gestures.csv  ->  models/gesture_clf.joblib"""
import csv
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import joblib
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from gestures import hand_features

base = os.path.join(os.path.dirname(__file__), "..")
rows = list(csv.reader(open(os.path.join(base, "data", "gestures.csv"))))[1:]
y = np.array([r[0] for r in rows])
groups = np.array([r[1] for r in rows])
left = np.array([r[2] == "1" for r in rows])
raw = np.array([[float(v) for v in r[3:]] for r in rows]).reshape(-1, 21, 3)
print(f"{len(y)} samples, {len(set(groups))} segments")

for lab in sorted(set(y)):
    n_seg = len(set(groups[y == lab]))
    print(f"{lab}: {int((y == lab).sum())} samples in {n_seg} segments")
    if n_seg < 6:
        raise SystemExit(f"Record more separate segments of '{lab}' (need at least 6, across both hands).")


def features(r, l):
    return np.array([hand_features(h, k) for h, k in zip(r, l)])


def augmented(r, l, labels, copies=2, sigma=0.03, seed=0):
    """Original samples plus noisy copies (landmark jitter ~3% of palm length)."""
    rng = np.random.default_rng(seed)
    size = np.linalg.norm(r[:, 9] - r[:, 0], axis=1)[:, None, None]
    X, Y = [features(r, l)], [labels]
    for _ in range(copies):
        noise = rng.normal(size=r.shape) * sigma * size
        noise[..., 2] *= 3                      # depth estimates are the least reliable coordinate
        X.append(features(r + noise, l))
        Y.append(labels)
    return np.vstack(X), np.concatenate(Y)


def make_model():
    return make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=0))


# split by recording segment (neighbouring frames are near-identical), every shape in both halves
tr, te = next(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=0).split(raw, y, groups))
Xtr, ytr = augmented(raw[tr], left[tr], y[tr])
model = make_model().fit(Xtr, ytr)
pred = model.predict(features(raw[te], left[te]))
print(classification_report(y[te], pred, zero_division=0))
print(confusion_matrix(y[te], pred, labels=model.classes_), model.classes_)

Xall, yall = augmented(raw, left, y)
joblib.dump(make_model().fit(Xall, yall), os.path.join(base, "models", "gesture_clf.joblib"))
print("saved models/gesture_clf.joblib")
