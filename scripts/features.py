"""Extract simple acoustic features from each cry recording.

Numpy/scipy only, so it runs in a bare environment.
Output: results/features.csv with one row per wav file.
"""
import csv
import glob
import os

import numpy as np
from scipy.io import wavfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "cleaned")
OUT = os.path.join(ROOT, "results", "features.csv")

FRAME = 512
HOP = 256
F0_MIN, F0_MAX = 250.0, 800.0  # typical infant cry fundamental range


def frames(x, size, hop):
    n = 1 + max(0, (len(x) - size) // hop)
    idx = np.arange(size)[None, :] + hop * np.arange(n)[:, None]
    return x[idx] * np.hanning(size)[None, :]


def median_f0(x, sr):
    """Crude autocorrelation pitch tracker on voiced frames."""
    f0s = []
    lo, hi = int(sr / F0_MAX), int(sr / F0_MIN)
    for fr in frames(x, 1024, 512):
        fr = fr - fr.mean()
        energy = np.sum(fr ** 2)
        if energy < 1e-6:
            continue
        ac = np.correlate(fr, fr, mode="full")[len(fr) - 1:]
        seg = ac[lo:hi]
        if seg.size == 0 or ac[0] <= 0:
            continue
        k = np.argmax(seg) + lo
        if ac[k] / ac[0] > 0.3:  # voicing threshold
            f0s.append(sr / k)
    if not f0s:
        return 0.0, 0.0
    return float(np.median(f0s)), float(np.std(f0s))


def extract(path):
    sr, x = wavfile.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x.astype(np.float64)
    x = x / (np.max(np.abs(x)) + 1e-9)
    duration = len(x) / sr

    fr = frames(x, FRAME, HOP)
    mag = np.abs(np.fft.rfft(fr, axis=1))
    freqs = np.fft.rfftfreq(FRAME, 1 / sr)
    power = mag ** 2 + 1e-12

    rms = np.sqrt(np.mean(fr ** 2, axis=1) / np.hanning(FRAME).mean() ** 2 + 1e-12)
    log_rms = 20 * np.log10(rms)
    silent_frac = float(np.mean(log_rms < (log_rms.max() - 30)))

    centroid = np.sum(freqs * power, axis=1) / np.sum(power, axis=1)
    cum = np.cumsum(power, axis=1) / np.sum(power, axis=1, keepdims=True)
    rolloff = freqs[np.argmax(cum >= 0.85, axis=1)]
    flatness = np.exp(np.mean(np.log(power), axis=1)) / np.mean(power, axis=1)
    zcr = np.mean(np.abs(np.diff(np.sign(fr), axis=1)) > 0, axis=1)

    # Log energy in 8 bands across the spectrum, averaged over time.
    edges = np.linspace(0, sr / 2, 9)
    bands = [
        np.log10(np.mean(power[:, (freqs >= lo) & (freqs < hi)].sum(axis=1)) + 1e-12)
        for lo, hi in zip(edges[:-1], edges[1:])
    ]

    f0_med, f0_sd = median_f0(x, sr)

    row = {
        "duration_s": duration,
        "rms_mean": float(rms.mean()),
        "rms_std": float(rms.std()),
        "silent_frac": silent_frac,
        "centroid_mean": float(centroid.mean()),
        "centroid_std": float(centroid.std()),
        "rolloff_mean": float(rolloff.mean()),
        "flatness_mean": float(flatness.mean()),
        "zcr_mean": float(zcr.mean()),
        "f0_median": f0_med,
        "f0_sd": f0_sd,
    }
    for i, b in enumerate(bands):
        row[f"band{i}"] = float(b)
    return row


def main():
    paths = sorted(glob.glob(os.path.join(DATA, "*", "*.wav")))
    rows = []
    for p in paths:
        feat = extract(p)
        feat["path"] = os.path.relpath(p, ROOT)
        rows.append(feat)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
