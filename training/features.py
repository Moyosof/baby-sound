"""Feature extraction shared (bit-for-bit in spirit) with docs/features.js.

Pipeline: mono 8 kHz float audio -> peak normalise -> 256-pt Hann frames, hop 128
-> power spectrum -> 32 mel bands (20-4000 Hz) -> log -> 13 MFCCs.
Clip vector = mean+std of log-mel (64) + mean+std of MFCC (26) = 90 dims.
Keep this file and features.js in lockstep; scripts/parity_check verifies it.
"""
import numpy as np

SR = 8000
N_FFT = 256
HOP = 128
N_MELS = 32
N_MFCC = 13
FMIN, FMAX = 20.0, 4000.0


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank():
    n_bins = N_FFT // 2 + 1
    mels = np.linspace(hz_to_mel(FMIN), hz_to_mel(FMAX), N_MELS + 2)
    hz = mel_to_hz(mels)
    bin_hz = np.arange(n_bins) * SR / N_FFT
    fb = np.zeros((N_MELS, n_bins))
    for m in range(N_MELS):
        lo, c, hi = hz[m], hz[m + 1], hz[m + 2]
        up = (bin_hz - lo) / (c - lo)
        down = (hi - bin_hz) / (hi - c)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


def dct_matrix():
    n = np.arange(N_MELS)
    k = np.arange(N_MFCC)[:, None]
    return np.cos(np.pi / N_MELS * (n + 0.5) * k)


FB = mel_filterbank()
DCT = dct_matrix()
WIN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)


def extract(x):
    x = np.asarray(x, dtype=np.float64)
    peak = np.max(np.abs(x)) if len(x) else 0.0
    if peak > 0:
        x = x / peak
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    n_frames = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = x[idx] * WIN
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    logmel = np.log(power @ FB.T + 1e-6)
    mfcc = logmel @ DCT.T
    return np.concatenate([logmel.mean(0), logmel.std(0), mfcc.mean(0), mfcc.std(0)])
