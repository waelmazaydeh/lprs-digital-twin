import math
import numpy as np


def wilson(k, n, z=1.96):
    """Wilson score interval for k successes in n trials, in percent."""
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (mid - half), 100 * (mid + half)


def seed_ci(values, n_boot=4000, seed=0):
    """Mean and 95 % bootstrap interval over independent simulation seeds."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    b = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def sign_flip_p(diff, n_perm=100_000, seed=0):
    """Two-sided paired permutation (sign-flip) test of a zero mean difference over seeds."""
    d = np.asarray(diff, float)
    if np.allclose(d, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    m = np.abs((rng.choice([-1.0, 1.0], (n_perm, len(d))) * d).mean(1))
    return float((1 + (m >= abs(d.mean()) - 1e-12).sum()) / (n_perm + 1))


def holm(p):
    """Holm-adjusted p values."""
    p = np.asarray(p, float)
    order, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        out[i] = min(run, 1.0)
    return out
