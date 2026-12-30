"""Stochastic character-reader surrogate. It is NOT an OCR network and its constants are assumptions:
it exists to compare fusion rules when reads can be wrong, confidences imperfect and errors correlated."""
from dataclasses import dataclass
import numpy as np

ALPHABET = 36
LENGTH = 7


@dataclass(frozen=True)
class ReaderModel:
    h50: float = 9.0        # character height (px) at 50 % of peak per-character skill
    h_slope: float = 1.5
    theta50: float = 45.0
    theta_slope: float = 5.0
    blur50: float = 0.18       # blur / character height
    blur_slope: float = 0.04
    p_peak: float = 0.997
    vehicle_sd: float = 0.8  # plate-level difficulty (dirt, wear), in logits
    systematic: float = 0.03 # per camera-vehicle chance of a repeatable confusion
    conf_temp: float = 1.4   # >1 means over-confident reports
    conf_noise: float = 0.3


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def quality(tr, m):
    return (m.p_peak * _sig((tr["h_px"] - m.h50) / m.h_slope)
            * _sig((m.theta50 - tr["theta"]) / m.theta_slope)
            * _sig((m.blur50 - tr["blur"]) / m.blur_slope))


def read_tracks(tracks, seed=0, model=ReaderModel(), max_frames=10):
    """Return truth (n,L) and reads[i][c] = list of (chars, conf, weight) for up to max_frames frames."""
    rng = np.random.default_rng(seed + 10_000)
    n = len(tracks)
    truth = rng.integers(0, ALPHABET, (n, LENGTH))
    reads = []
    for i, row in enumerate(tracks):
        difficulty = rng.normal(0, model.vehicle_sd)
        per_cam = []
        for tr in row:
            # attempted wherever a detector would fire: plate in view, at least 60 % visible and q > 0.05,
            # whether or not the frame passes the readability predicate
            q = quality(tr, model)
            idx = np.flatnonzero((tr["visible"] >= 0.6) & (q > 0.05))
            if len(idx) > max_frames:
                idx = idx[np.linspace(0, len(idx) - 1, max_frames).round().astype(int)]
            sys_pos = rng.integers(LENGTH) if rng.random() < model.systematic else -1
            sys_chr = (truth[i, sys_pos] + 1 + rng.integers(ALPHABET - 1)) % ALPHABET if sys_pos >= 0 else 0
            frames = []
            for k in idx:
                p = _sig(_logit(q[k]) + difficulty)
                wrong = rng.random(LENGTH) >= p
                chars = np.where(wrong, (truth[i] + 1 + rng.integers(0, 5, LENGTH)) % ALPHABET, truth[i])
                if sys_pos >= 0:
                    chars[sys_pos] = sys_chr
                pc = np.full(LENGTH, p)
                pc = np.where(wrong, 0.55 * p, pc)   # wrong symbols tend to score lower
                conf = _sig(model.conf_temp * _logit(pc) + rng.normal(0, model.conf_noise, LENGTH))
                frames.append((chars, conf, float(q[k])))
            per_cam.append(frames)
        reads.append(per_cam)
    return truth, reads
