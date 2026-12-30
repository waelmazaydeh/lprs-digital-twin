"""Fusion of per-frame reads. Every rule returns (plate tuple or None, score >= 0)."""
import numpy as np
from .ocr_surrogate import ALPHABET


def _strings(frames):
    return [(tuple(int(v) for v in c), float(np.exp(np.mean(np.log(np.clip(p, 1e-6, 1))))), w)
            for c, p, w in frames]


def camera_summary(frames):
    """Confidence-weighted string vote inside one camera: (string, support share * mean confidence)."""
    s = _strings(frames)
    if not s:
        return None, 0.0
    total, mass = {}, 0.0
    for k, conf, _ in s:
        total[k] = total.get(k, 0.0) + conf
        mass += conf
    best = max(total, key=total.get)
    mean_conf = np.mean([c for k, c, _ in s if k == best])
    return best, float(total[best] / mass * mean_conf)


def best_single(cams):
    """Highest-confidence single frame from any camera (the union / OR rule)."""
    s = [r for f in cams for r in _strings(f)]
    if not s:
        return None, 0.0
    k, c, _ = max(s, key=lambda r: r[1])
    return k, c


def agreement(cams):
    """AND rule: two cameras must report the same string."""
    a = [camera_summary(f) for f in cams if f]
    if len(a) < 2:
        return None, 0.0
    a.sort(key=lambda r: -r[1])
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            if a[i][0] == a[j][0]:
                return a[i][0], float(min(a[i][1], a[j][1]))
    return None, 0.0


def majority(cams):
    """Unweighted plate-level majority over all frames of all cameras."""
    s = [r[0] for f in cams for r in _strings(f)]
    if not s:
        return None, 0.0
    total = {}
    for k in s:
        total[k] = total.get(k, 0) + 1
    best = max(total, key=total.get)
    return best, total[best] / len(s)


def weighted_vote(cams):
    return camera_summary([r for f in cams for r in f])


def dempster_shafer(cams, reliability=0.9):
    """Each camera is one evidence source with mass on its singleton plate and on Theta.
    Dempster's rule is applied across cameras; returns belief of the winning string."""
    bel, theta = {}, 1.0
    for frames in cams:
        k, c = camera_summary(frames)
        if k is None:
            continue
        m = reliability * min(c, 0.999)
        new = {}
        for h, v in bel.items():                 # existing singleton with Theta, or agreement
            new[h] = new.get(h, 0.0) + v * ((1 - m) + (m if h == k else 0.0))
        new[k] = new.get(k, 0.0) + theta * m
        theta *= (1 - m)
        z = sum(new.values()) + theta            # 1 - conflict
        bel = {h: v / z for h, v in new.items()}
        theta /= z
    if not bel:
        return None, 0.0
    best = max(bel, key=bel.get)
    return best, float(bel[best])


def cef(cams, gamma=0.5, geometry_weighted=False):
    """Character Evidence Fusion (CEF): per-position log-linear pooling of character confidences,
    frame correlation discounted by n^-gamma. geometry_weighted=True is the ablated variant."""
    frames = [r for f in cams for r in f]
    if not frames:
        return None, 0.0
    chars = np.array([r[0] for r in frames])
    conf = np.clip(np.array([r[1] for r in frames]), 1.0 / ALPHABET, 0.995)
    w = np.array([r[2] for r in frames]) if geometry_weighted else np.ones(len(frames))
    w = w / max(w.max(), 1e-9) / len(frames) ** gamma
    L = chars.shape[1]
    score = np.zeros((L, ALPHABET))
    for wi, c, p in zip(w, chars, conf):
        other = wi * np.log((1 - p) / (ALPHABET - 1))
        score += other[:, None]
        score[np.arange(L), c] += wi * np.log(p) - other
    best = score.argmax(1)
    return tuple(int(v) for v in best), margin(score, best)


def margin(score, best):
    """Plate score -ln(1 - P) with P the product over positions of the winning posteriors, computed from the residual masses.
    It orders plates exactly as P does, but P itself rounds to 1.0 in double precision once about 17 confident frames agree,
    and an acceptance threshold can then no longer separate the strongest reads."""
    gap = score - score[np.arange(len(best)), best][:, None]
    gap[np.arange(len(best)), best] = -np.inf
    nlp = np.log1p(np.exp(gap).sum(1)).sum()             # -ln P
    return float(-np.log(max(-np.expm1(-nlp), 1e-300)))


RULES = {"OR (best frame)": best_single, "AND (agreement)": agreement, "Majority": majority,
         "Confidence-weighted": weighted_vote, "Dempster-Shafer": dempster_shafer, "CEF (proposed)": cef,
         "CEF, geometry-weighted": lambda cams: cef(cams, geometry_weighted=True)}


def fuse_all(truth, reads):
    """rule -> (score array, correct array); score is -1 when nothing was output."""
    out = {}
    for name, rule in RULES.items():
        sc, ok = np.full(len(truth), -1.0), np.zeros(len(truth), bool)
        for i, cams in enumerate(reads):
            k, s = rule(cams)
            if k is not None:
                sc[i], ok[i] = s, k == tuple(int(v) for v in truth[i])
        out[name] = (sc, ok)
    return out


def threshold_for_false_rate(score, correct, target):
    """Smallest acceptance threshold whose false-read share of all passages is <= target."""
    bad = np.sort(score[(~correct) & (score >= 0)])[::-1]
    k = int(np.floor(target * len(score)))
    return 0.0 if len(bad) <= k else float(np.nextafter(bad[k], np.inf))
