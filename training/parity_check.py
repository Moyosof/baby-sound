"""Check docs/features.js and training/features.py agree, and JS predictions match sklearn.
Usage: python3 training/parity_check.py <wav> [<wav> ...]"""
import json, os, subprocess, sys, wave
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from features import extract
here = os.path.dirname(os.path.abspath(__file__))
model = json.load(open(os.path.join(here, "..", "docs", "model.json")))
js = os.path.join(here, "..", "docs", "features.js")
worst = 0
for f in sys.argv[1:]:
    w = wave.open(f); a = np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32768.0
    py = extract(a)
    z = (py - np.array(model["mean"])) / np.array(model["scale"])
    logits = np.array(model["coef"]) @ z + np.array(model["intercept"])
    pylab = model["labels"][int(np.argmax(logits))]
    out = subprocess.run(["node", "-e", f"""
const F=require({json.dumps(js)});const m=require({json.dumps(os.path.join(here,'..','docs','model.json'))});
const x=JSON.parse(require('fs').readFileSync(0,'utf8'));const f=F.extract(x);
console.log(JSON.stringify({{f, top:F.predict(m,f)[0].label}}));"""], input=json.dumps(a.tolist()), capture_output=True, text=True, check=True)
    r = json.loads(out.stdout)
    diff = np.max(np.abs(np.array(r["f"]) - py)); worst = max(worst, diff)
    print(os.path.basename(f)[:20], "max feature diff %.2e" % diff, "py:", pylab, "js:", r["top"])
assert worst < 1e-6, worst
print("PARITY OK")
