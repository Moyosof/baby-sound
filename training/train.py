"""Train the cry classifier and export weights for the browser.

Usage: python3 training/train.py <donateacry_corpus_cleaned_and_updated_data dir>
"""
import glob, json, os, sys, wave
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from features import extract, SR

LABELS = ["hungry", "tired", "belly_pain", "burping", "discomfort"]


def load(path):
    with wave.open(path) as w:
        assert w.getframerate() == SR and w.getsampwidth() == 2
        a = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)
        if w.getnchannels() > 1:
            a = a.reshape(-1, w.getnchannels()).mean(1)
    return a / 32768.0


root = sys.argv[1]
X, y = [], []
for i, lab in enumerate(LABELS):
    for f in sorted(glob.glob(os.path.join(root, lab, "*.wav"))):
        X.append(extract(load(f)))
        y.append(i)
X, y = np.array(X), np.array(y)
print("clips per class:", {l: int((y == i).sum()) for i, l in enumerate(LABELS)})

model = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000))
cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=0)
pred = cross_val_predict(model, X, y, cv=cv)
print("cross-validated balanced accuracy: %.2f (chance = 0.20)" % balanced_accuracy_score(y, pred))
print(classification_report(y, pred, target_names=LABELS, zero_division=0))

model.fit(X, y)
sc, lr = model[0], model[1]
out = {
    "labels": LABELS,
    "mean": sc.mean_.tolist(),
    "scale": sc.scale_.tolist(),
    "coef": lr.coef_.tolist(),
    "intercept": lr.intercept_.tolist(),
    "cv_balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 3),
}
dst = os.path.join(os.path.dirname(__file__), "..", "docs", "model.json")
with open(dst, "w") as fh:
    json.dump(out, fh)
print("wrote", os.path.abspath(dst))
