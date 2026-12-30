"""E28-E32: probability construction in CEF, evidence tempering, calibration, thresholds, unseen fonts.
    python python/run_review.py        (needs models/recogniser.npz; run after run_rendered.py)"""
import json, multiprocessing, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from lprs_twin.fusion import cef, margin, threshold_for_false_rate, fuse_all, RULES
from lprs_twin.layouts import matched_layouts
from lprs_twin.ocr_surrogate import ReaderModel, read_tracks
from lprs_twin.readability import simulate
from lprs_twin.rendering import Renderer, sample_look, plate_corners
from lprs_twin.stats import seed_ci
import run_rendered as rr
from run_experiments import base_scene

OUT, VAL, TEST = rr.OUT, list(rr.VAL), list(rr.TEST)
GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0)
PAIRS = ("Dual partitioned", "Dual-side")
TTF = Path(matplotlib.get_data_path()) / "fonts/ttf"
FONTS = {"DejaVu Sans Mono Bold (training font)": None, "DejaVu Sans Bold": TTF / "DejaVuSans-Bold.ttf", "DejaVu Serif Bold": TTF / "DejaVuSerif-Bold.ttf",
         "Liberation Mono Bold": Path("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"),
         "Liberation Sans Narrow Bold": Path("/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf")}


def full_probs(p, X, batch=512):
    from lprs_twin import recogniser as rec
    out = []
    for i in range(0, len(X), batch):
        a = X[i:i + batch]
        b = np.zeros((batch, *X.shape[1:]), np.float32); b[:len(a)] = a.astype(np.float32) / 255
        out.append(np.asarray(rec._probs(p, b))[:len(a)].astype(np.float32))
    return np.concatenate(out)


def cef_full(P, gamma, T=1.0, floor=0.005 / 35):
    """CEF on complete softmax vectors P (frames, 7, 36), optionally temperature scaled. Same clipping range as the default."""
    if len(P) == 0:
        return None, 0.0
    L = np.log(np.clip(P, 1e-12, 1)) / T
    Q = np.exp(L - L.max(-1, keepdims=True)); Q /= Q.sum(-1, keepdims=True)
    S = np.log(np.clip(Q, floor, .995)).sum(0) / len(P) ** gamma
    b = S.argmax(-1)
    return tuple(int(v) for v in b), margin(S, b)


def scale(P, T):
    L = np.log(np.clip(P, 1e-12, 1)) / T
    Q = np.exp(L - L.max(-1, keepdims=True))
    return Q / Q.sum(-1, keepdims=True)


def ece(conf, ok, bins=15):
    """Expected calibration error with equal-count bins."""
    o = np.argsort(conf)
    return float(sum(len(b) * abs(conf[b].mean() - ok[b].mean()) for b in np.array_split(o, bins)) / len(conf))


def score(fn, data, seeds):
    sc, ok, per = [], [], []
    for s in seeds:
        truth, items = data[s]
        r = [fn(x) for x in items]
        sc.append(np.array([-1.0 if k is None else v for k, v in r])); ok.append(np.array([k is not None and k == tuple(int(c) for c in t) for (k, _), t in zip(r, truth)]))
    return sc, ok


def evaluate(fn, data, target=.005):
    vs, vk = score(fn, data, VAL); ts, tk = score(fn, data, TEST)
    thr = threshold_for_false_rate(np.concatenate(vs), np.concatenate(vk), target)
    good = np.array([100 * ((a >= max(thr, 0)) & k).mean() for a, k in zip(ts, tk)]); bad = np.array([100 * ((a >= max(thr, 0)) & ~k).mean() for a, k in zip(ts, tk)])
    s, k = np.concatenate(ts), np.concatenate(tk)
    m = s >= 0
    g, b = seed_ci(good), seed_ci(bad)
    return dict(threshold=thr, correct=g[0], correct_lo=g[1], correct_hi=g[2], **{"false": b[0]}, raw_correct=100 * k.mean(), plate_ece=ece(1 - np.exp(-s[m]), k[m].astype(float))), good


def font_job(job):
    seed, n, font, hard = job
    rng, R = np.random.default_rng(seed), Renderer(rr.PLATE, font_path=font)
    X, Y, G = np.empty((n, 32, 140), np.uint8), np.empty((n, 7), int), np.empty((n, 3))
    for i in range(n):
        cam, z, th, h, br = rr.random_view(rng)
        look = sample_look(rng, dirt_mean=4.0 if hard == "heavy dirt" else 1.5)
        c, d = cam.project(np.array([[0, .5, z], [0, .5, z - .01]]))[0]
        v = (d - c) / max(np.linalg.norm(d - c), 1e-9) * br * h
        gain, noise = rng.uniform(.8, 1.15), 1.0
        if hard == "low light": gain, noise = rng.uniform(.10, .25), 1.5
        X[i] = 255 * R.crop(R.texture(look), plate_corners(cam, 0, .5, z, rr.PLATE), v, rng, defocus=rng.uniform(1.0, 1.6) if hard == "strong defocus" else rng.uniform(.5, .9), gain=gain, noise=noise)
        Y[i], G[i] = look.text, (h, th, br)
    return X, Y, G


def main():
    from lprs_twin import recogniser as rec
    T0 = time.time(); say = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)
    p = rec.load(ROOT / "models/recogniser.npz")
    pool = ProcessPoolExecutor(multiprocessing.cpu_count(), mp_context=multiprocessing.get_context("spawn"))
    # E32 unseen fonts and image conditions
    rows = []
    for name, font, hard in [(k, v, "") for k, v in FONTS.items()] + [("training font, " + h, None, h) for h in ("low light", "strong defocus", "heavy dirt")]:
        if font is not None and not Path(font).exists():
            say("font missing", font); continue
        r = list(pool.map(font_job, [(9100 + k, 2000, font, hard) for k in range(2)]))
        X, Y, G = (np.concatenate([a[k] for a in r]) for k in range(3))
        ok = full_probs(p, X).argmax(-1) == Y
        m = (G[:, 0] >= 15) & (G[:, 1] <= 35) & (G[:, 2] <= .12)
        rows.append(dict(condition=name, crops=len(Y), plate_all=100 * ok.all(1).mean(), char_all=100 * ok.mean(), n_inside=int(m.sum()), plate_inside=100 * ok[m].all(1).mean(), char_inside=100 * ok[m].mean()))
    pd.DataFrame(rows).round(3).to_csv(OUT / "e32_domain_shift.csv", index=False); say(rows)

    lay = matched_layouts(rr.ROAD)
    cams = []                                            # same camera list as run_rendered.py, hence the same images
    for cs in lay.values():
        cams += [c for c in cs if c not in cams]
    cnn = {n: {} for n in PAIRS}
    vp, vy, tp, ty = [], [], [], []
    for seed, X, meta, truth, flags, lane in pool.map(rr.passages, [(s, cams) for s in VAL + TEST]):
        P = full_probs(p, X)
        i, c = meta[:, 0].astype(int), meta[:, 1].astype(int)
        (vp if seed in VAL else tp).append(P[::3]); (vy if seed in VAL else ty).append(truth[i][::3])
        for n in PAIRS:
            ids = [cams.index(k) for k in lay[n]]
            cnn[n][seed] = (truth, [P[(i == v) & np.isin(c, ids)] for v in range(len(truth))])
    vp, vy, tp, ty = map(np.concatenate, (vp, vy, tp, ty))
    say("streams read", tp.shape)
    # E30 calibration of single-frame character confidence
    nll = lambda P, y, T: -np.log(np.clip(np.take_along_axis(scale(P, T), y[..., None], -1), 1e-12, 1)).mean()
    T = float(minimize_scalar(lambda t: nll(vp, vy, t), bounds=(.3, 5), method="bounded").x)
    rows = []
    for nm, t in (("as trained", 1.0), ("temperature scaled", T)):
        Q = scale(tp, t); c, k = Q.max(-1).ravel(), (Q.argmax(-1) == ty).ravel().astype(float)
        wrong = Q.argmax(-1) != ty                       # how the mass left by a wrong or unsure top symbol is really spread
        rows.append(dict(reader=nm, temperature=t, characters=len(c), accuracy=100 * k.mean(), mean_confidence=100 * c.mean(), ece=100 * ece(c, k), nll=nll(tp, ty, t)))
    Q = tp; top = np.sort(Q, -1)[..., ::-1]; res = 1 - top[..., 0]; u = res > .05
    rows.append(dict(reader="share of residual on second symbol (residual > 0.05)", temperature=np.nan, characters=int(u.sum()), accuracy=100 * float((top[..., 1][u] / res[u]).mean())))
    pd.DataFrame(rows).round(4).to_csv(OUT / "e30_calibration.csv", index=False); say(rows)
    # E28/E29 input form and gamma
    top1 = lambda P: [[(q.argmax(-1), q.max(-1), 1.0) for q in P]]
    rows, per = [], {}
    for n in PAIRS:
        for g in GAMMAS:
            for nm, fn in (("top-1 with uniform residual", lambda P, g=g: cef(top1(P), g)), ("full softmax", lambda P, g=g: cef_full(P, g)), ("full softmax, temperature scaled", lambda P, g=g: cef_full(P, g, T))):
                r, per[(n, g, nm)] = evaluate(fn, cnn[n])
                rows.append(dict(reader="trained recogniser", layout=n, input=nm, gamma=g, **r))
        for nm in ("full softmax", "full softmax, temperature scaled"):
            d = seed_ci(per[(n, .5, nm)] - per[(n, .5, "top-1 with uniform residual")])
            say(n, nm, "minus top-1", d); rows[-1 if False else next(i for i, x in enumerate(rows) if x["layout"] == n and x["input"] == nm and x["gamma"] == .5)].update(diff=d[0], diff_lo=d[1], diff_hi=d[2])
    for var, model in (("surrogate, nominal", ReaderModel()), ("surrogate, correlated errors x3", ReaderModel(systematic=.09)), ("surrogate, over-confident", ReaderModel(conf_temp=2.5, conf_noise=1.0))):
        for n in PAIRS:
            data = {}
            for s in VAL + TEST:
                if var == "surrogate, nominal":
                    sur.setdefault(n, {})[s] = simulate(lay[n], base_scene(s), rr.PLATE, rr.CRIT)
                t, r = read_tracks(sur[n][s], seed=s, model=model)
                data[s] = (t, r)
            for g in GAMMAS:
                r, _ = evaluate(lambda x, g=g: cef(x, g), data)
                rows.append(dict(reader=var, layout=n, input="top-1 with uniform residual", gamma=g, **r))
        say(var)
    pd.DataFrame(rows).round(6).to_csv(OUT / "e28_cef_gamma_input.csv", index=False)
    # E31 every acceptance threshold used in the paper
    a = pd.read_csv(OUT / "e8_fusion.csv")[["layout", "reader", "rule", "threshold"]]
    b = pd.read_csv(OUT / "e13_rendered_fusion.csv")[["layout", "rule", "threshold"]].assign(reader="trained recogniser")
    pd.concat([a, b]).round(6).to_csv(OUT / "e31_thresholds.csv", index=False)
    say("done")


sur = {}
if __name__ == "__main__":
    main()
