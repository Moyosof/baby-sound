// "What kind of sound is this?" gate, using Google's YAMNet (AudioSet, 521 classes) in TensorFlow.js.
// Runs before the cry-reason model so adult talking and babbling don't get "translated".
(function (root) {
  const TFJS_URL = "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js";
  const YAMNET_URL = "https://tfhub.dev/google/tfjs-model/yamnet/tfjs/1";
  const SR = 16000;

  // AudioSet class indices (yamnet_class_map.csv)
  const CRY = [19, 20, 21];       // Crying/sobbing, Baby cry/infant cry, Whimper
  const SPEECH = [0, 1, 2, 3];    // Speech, Child speech, Conversation, Narration
  const BABBLE = [4, 14];         // Babbling, Baby laughter

  // Calibrated on donateacry cries vs. adult speech at normal and sped-up (squeaky) pitch.
  const MIN_CRY_PEAK = 0.5;       // some frame must clearly contain crying
  const MIN_BABBLE_PEAK = 0.5;
  const MIN_SPEECH_PEAK = 0.4;

  let loading = null;

  function loadScript(src) {
    return new Promise((res, rej) => {
      const s = document.createElement("script");
      s.src = src; s.onload = res; s.onerror = () => rej(new Error("script " + src));
      document.head.appendChild(s);
    });
  }

  function load() {
    if (!loading) {
      loading = (async () => {
        if (!root.tf) await loadScript(TFJS_URL);
        await root.tf.ready();
        return root.tf.loadGraphModel(YAMNET_URL, { fromTFHub: true });
      })();
      loading.catch(() => { loading = null; });
    }
    return loading;
  }

  function scoreFrames(model, wave) {
    const tf = root.tf;
    return tf.tidy(() => model.execute(tf.tensor1d(wave))[0].arraySync());
  }

  // wave: Float32Array, mono, 16 kHz
  async function classify(wave) {
    const model = await load();
    let peak = 0;
    for (const v of wave) peak = Math.max(peak, Math.abs(v));
    if (peak === 0) return { kind: "silence" };
    const x = new Float32Array(wave.length);
    for (let i = 0; i < wave.length; i++) x[i] = (wave[i] / peak) * 0.9;

    let frames = scoreFrames(model, x);
    // Some GPUs (or a backgrounded tab) return near-empty scores; redo once on the CPU.
    const best = Math.max(...frames.map((r) => Math.max(...r)));
    if (best < 0.05 && root.tf.getBackend() !== "cpu") {
      const prev = root.tf.getBackend();
      await root.tf.setBackend("cpu");
      try { frames = scoreFrames(model, x); } finally { await root.tf.setBackend(prev); }
    }

    const sum = (row, ids) => ids.reduce((s, i) => s + row[i], 0);
    const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
    const cry = frames.map((r) => sum(r, CRY));
    const speech = frames.map((r) => sum(r, SPEECH));
    const babble = frames.map((r) => sum(r, BABBLE));
    const s = {
      cryMean: mean(cry), cryPeak: Math.max(...cry),
      speechMean: mean(speech), speechPeak: Math.max(...speech),
      babbleMean: mean(babble), babblePeak: Math.max(...babble),
    };

    let kind = "other";
    if (s.cryPeak >= MIN_CRY_PEAK && s.cryMean >= s.speechMean && s.cryMean >= s.babbleMean) kind = "cry";
    else if (s.babblePeak >= MIN_BABBLE_PEAK && s.babbleMean >= s.speechMean * 0.8) kind = "babble";
    else if (s.speechPeak >= MIN_SPEECH_PEAK) kind = "speech";
    return { kind, ...s };
  }

  root.SoundDetector = { SR, load, classify };
})(self);
