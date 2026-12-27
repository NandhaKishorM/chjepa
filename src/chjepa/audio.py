"""16 kHz Physical Audio Spectral Encoder for Multimodal JEPA."""

from __future__ import annotations

import math

import numpy as np


class AudioSpecEncoder:
    """Encode 16 kHz acoustic chunks -> 20-d log-spectral + physical energy/friction signature."""

    def __init__(self, sr: int = 16000, n_bands: int = 16):
        self.sr = int(sr)
        self.n_bands = int(n_bands)

    def encode(self, wav: np.ndarray) -> np.ndarray:
        x = np.asarray(wav, dtype=np.float64).ravel()
        if len(x) < 64:
            return np.zeros(self.n_bands + 4, dtype=np.float64)
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        peak = float(np.max(np.abs(x)))
        crest = peak / max(rms, 1e-5)

        win = np.hanning(len(x))
        spec = np.abs(np.fft.rfft(x * win)) + 1e-9
        freqs = np.fft.rfftfreq(len(x), d=1.0 / self.sr)

        edges = np.geomspace(40.0, 4000.0, self.n_bands + 1)
        bands = np.zeros(self.n_bands, dtype=np.float64)
        for b in range(self.n_bands):
            m = (freqs >= edges[b]) & (freqs < edges[b + 1])
            bands[b] = float(np.log1p(np.mean(spec[m]) if np.any(m) else 0.0))

        low_e = float(np.mean(spec[(freqs >= 60) & (freqs <= 320)]))
        slosh_e = float(np.mean(spec[(freqs >= 380) & (freqs <= 850)]))
        ice_e = float(np.mean(spec[(freqs >= 1000) & (freqs <= 2200)]))
        centroid = float(np.sum(freqs * spec) / max(np.sum(spec), 1e-8)) / 2000.0
        extra = np.array(
            [
                math.log1p(rms * 25.0),
                min(4.0, crest) * 0.25,
                math.log1p(slosh_e / max(low_e, 1e-4)),
                0.6 * math.log1p(ice_e / max(low_e, 1e-4)) + 0.4 * centroid,
            ],
            dtype=np.float64,
        )
        return np.concatenate([bands, extra])
