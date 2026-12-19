# Baby Sound 👶

A phone-friendly web demo that listens to a baby cry for 7 seconds and guesses why:
**hungry, tired, belly pain, needs to burp, or uncomfortable**.

Runs fully in the browser. No server, no audio leaves the phone.

> Demo only, not a medical tool. Accuracy is low (see below). Always check on the baby yourself.

## How it works

1. The page records 7 s from the mic (`MediaRecorder`), decodes it and resamples to 8 kHz mono (`OfflineAudioContext`).
2. `docs/features.js` turns the audio into 90 numbers: mean/std of 32 log-mel bands and 13 MFCCs.
3. A sound detector (Google YAMNet, TensorFlow.js) decides whether the clip is a baby **crying**, **babbling**, or someone **talking**. Only cries go on to step 4. If YAMNet cannot load, a pitch check (reject below 220 Hz) is used instead.
4. A logistic-regression model (`docs/model.json`, ~3 KB) scores the 5 classes.
5. The guess is shown and spoken in first person ("I'm hungry! Please feed me.") with the browser's text-to-speech.

Training uses the public [donateacry corpus](https://github.com/gveres/donateacry-corpus) (457 clips).

## Honest accuracy

| | |
|---|---|
| Cross-validated balanced accuracy | ~0.33 (chance is 0.20) |
| Clips per class | hungry 382 · discomfort 27 · tired 24 · belly pain 16 · burping 8 |

The dataset is tiny and lopsided, so the model is weak. Class weighting stops it from just saying "hungry"
every time, at the cost of more wrong guesses overall. Real gains will come from the baby's own cries.

## Feedback loop

After each guess the page asks *"What did it turn out to be?"*. Answers (features + label, no audio) are saved
in the phone's browser and can be downloaded as `baby-sound-feedback.json` for retraining.

## Run locally

```bash
python3 -m http.server -d docs 8000   # open http://localhost:8000 (mic needs localhost or HTTPS)
```

## Retrain

```bash
git clone --depth 1 https://github.com/gveres/donateacry-corpus.git data/donateacry-corpus
pip install -r training/requirements.txt
python3 training/train.py data/donateacry-corpus/donateacry_corpus_cleaned_and_updated_data
python3 training/parity_check.py data/donateacry-corpus/donateacry_corpus_cleaned_and_updated_data/hungry/*.wav
```

`parity_check.py` confirms the browser feature code matches the Python training code.

## Deploy

GitHub Actions publishes `docs/` to GitHub Pages on every push to `main`.
One-time setup: **Settings → Pages → Source: GitHub Actions**.

## Next steps

- Fold downloaded feedback into training (weight the baby's own cries higher).
- Swap the hand-built features for a pretrained audio embedding (e.g. YAMNet) once there's more data.
