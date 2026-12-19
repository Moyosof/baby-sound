// Port of training/features.py. Keep the two in lockstep (see training/parity_check.mjs).
(function (root) {
  const SR = 8000, N_FFT = 256, HOP = 128, N_MELS = 32, N_MFCC = 13, FMIN = 20, FMAX = 4000;
  const N_BINS = N_FFT / 2 + 1;

  const hzToMel = (f) => 2595 * Math.log10(1 + f / 700);
  const melToHz = (m) => 700 * (Math.pow(10, m / 2595) - 1);

  // Mel filterbank [N_MELS][N_BINS]
  const FB = (() => {
    const lo = hzToMel(FMIN), hi = hzToMel(FMAX);
    const hz = [];
    for (let i = 0; i < N_MELS + 2; i++) hz.push(melToHz(lo + ((hi - lo) * i) / (N_MELS + 1)));
    const fb = [];
    for (let m = 0; m < N_MELS; m++) {
      const row = new Float64Array(N_BINS);
      const [l, c, h] = [hz[m], hz[m + 1], hz[m + 2]];
      for (let b = 0; b < N_BINS; b++) {
        const f = (b * SR) / N_FFT;
        row[b] = Math.max(0, Math.min((f - l) / (c - l), (h - f) / (h - c)));
      }
      fb.push(row);
    }
    return fb;
  })();

  const DCT = (() => {
    const d = [];
    for (let k = 0; k < N_MFCC; k++) {
      const row = new Float64Array(N_MELS);
      for (let n = 0; n < N_MELS; n++) row[n] = Math.cos((Math.PI / N_MELS) * (n + 0.5) * k);
      d.push(row);
    }
    return d;
  })();

  const WIN = Float64Array.from({ length: N_FFT }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N_FFT));
  const COS = new Float64Array(N_BINS * N_FFT), SIN = new Float64Array(N_BINS * N_FFT);
  for (let k = 0; k < N_BINS; k++)
    for (let n = 0; n < N_FFT; n++) {
      COS[k * N_FFT + n] = Math.cos((2 * Math.PI * k * n) / N_FFT);
      SIN[k * N_FFT + n] = Math.sin((2 * Math.PI * k * n) / N_FFT);
    }

  function extract(input) {
    let x = Float64Array.from(input);
    let peak = 0;
    for (const v of x) peak = Math.max(peak, Math.abs(v));
    if (peak > 0) for (let i = 0; i < x.length; i++) x[i] /= peak;
    if (x.length < N_FFT) { const p = new Float64Array(N_FFT); p.set(x); x = p; }
    const nFrames = 1 + Math.floor((x.length - N_FFT) / HOP);

    const melSum = new Float64Array(N_MELS), melSq = new Float64Array(N_MELS);
    const mfSum = new Float64Array(N_MFCC), mfSq = new Float64Array(N_MFCC);
    const frame = new Float64Array(N_FFT), power = new Float64Array(N_BINS), logmel = new Float64Array(N_MELS);

    for (let t = 0; t < nFrames; t++) {
      const off = t * HOP;
      for (let n = 0; n < N_FFT; n++) frame[n] = x[off + n] * WIN[n];
      for (let k = 0; k < N_BINS; k++) {
        let re = 0, im = 0;
        const base = k * N_FFT;
        for (let n = 0; n < N_FFT; n++) { re += frame[n] * COS[base + n]; im -= frame[n] * SIN[base + n]; }
        power[k] = re * re + im * im;
      }
      for (let m = 0; m < N_MELS; m++) {
        let s = 0;
        const row = FB[m];
        for (let k = 0; k < N_BINS; k++) s += power[k] * row[k];
        const v = Math.log(s + 1e-6);
        logmel[m] = v; melSum[m] += v; melSq[m] += v * v;
      }
      for (let k = 0; k < N_MFCC; k++) {
        let s = 0;
        for (let n = 0; n < N_MELS; n++) s += logmel[n] * DCT[k][n];
        mfSum[k] += s; mfSq[k] += s * s;
      }
    }
    const out = [];
    const stats = (sum, sq) => {
      const mean = Array.from(sum, (s) => s / nFrames);
      const std = Array.from(sq, (q, i) => Math.sqrt(Math.max(0, q / nFrames - mean[i] * mean[i])));
      return [mean, std];
    };
    const [mm, ms] = stats(melSum, melSq), [fm, fs] = stats(mfSum, mfSq);
    return out.concat(mm, ms, fm, fs);
  }

  function predict(model, feats) {
    const z = feats.map((v, i) => (v - model.mean[i]) / model.scale[i]);
    const logits = model.coef.map((w, c) => w.reduce((s, wi, i) => s + wi * z[i], model.intercept[c]));
    const mx = Math.max(...logits);
    const ex = logits.map((l) => Math.exp(l - mx));
    const tot = ex.reduce((a, b) => a + b, 0);
    return model.labels.map((label, i) => ({ label, p: ex[i] / tot })).sort((a, b) => b.p - a.p);
  }

  // Median fundamental frequency (Hz) of the loud, voiced frames, via normalised autocorrelation.
  // Baby cries sit roughly 300-600 Hz; adult speech roughly 85-255 Hz (detects 70-900 Hz). Returns {f0, voiced}.
  function estimatePitch(input) {
    const N = 512, H = 256, minLag = Math.floor(SR / 900), maxLag = Math.floor(SR / 70);
    const x = Float64Array.from(input);
    let peak = 0;
    for (const v of x) peak = Math.max(peak, Math.abs(v));
    if (peak === 0) return { f0: 0, voiced: 0 };
    const energies = [], starts = [];
    for (let s = 0; s + N <= x.length; s += H) {
      let e = 0;
      for (let n = 0; n < N; n++) e += x[s + n] * x[s + n];
      energies.push(e / N); starts.push(s);
    }
    const maxE = Math.max(...energies, 0);
    const f0s = [];
    for (let i = 0; i < starts.length; i++) {
      if (energies[i] < 0.05 * maxE) continue;
      const s = starts[i];
      let e0 = 0;
      for (let n = 0; n < N; n++) e0 += x[s + n] * x[s + n];
      let best = 0, bestLag = 0;
      for (let lag = minLag; lag <= maxLag; lag++) {
        let r = 0, e1 = 0;
        for (let n = 0; n < N - lag; n++) { r += x[s + n] * x[s + n + lag]; e1 += x[s + n + lag] * x[s + n + lag]; }
        const c = r / Math.sqrt(e0 * e1 + 1e-12);
        if (c > best) { best = c; bestLag = lag; }
      }
      if (best > 0.6) f0s.push(SR / bestLag);
    }
    if (!f0s.length) return { f0: 0, voiced: 0 };
    f0s.sort((a, b) => a - b);
    return { f0: f0s[Math.floor(f0s.length / 2)], voiced: f0s.length };
  }

  const api = { SR, extract, predict, estimatePitch };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.CryFeatures = api;
})(typeof self !== "undefined" ? self : this);
