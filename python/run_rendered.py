"""E12-E14: rendered plate crops read by a trained recogniser.   python python/run_rendered.py
Stages: train the recogniser, measure it and fit the surrogate, then compare layouts and fusion rules.
Seeds: recogniser training 5000+, reader measurement 6000+, thresholds 1000-1019, test 1100-1139."""
import json, multiprocessing, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from lprs_twin.geometry import Road, Camera
from lprs_twin.layouts import matched_layouts
from lprs_twin.readability import Criteria, simulate
from lprs_twin.rendering import Renderer, sample_look, plate_corners, LENGTH
from lprs_twin.ocr_surrogate import ReaderModel, quality
from lprs_twin.fusion import fuse_all, threshold_for_false_rate
from lprs_twin.stats import seed_ci
from lprs_twin.traffic import flow_traffic

PLATE = json.loads((ROOT / "configs/plates.json").read_text())["EU"]
OUT, CRIT, ROAD = ROOT / "results", Criteria(), Road()
N_TRAIN, N_MEASURE = 100_000, 40_000
VAL, TEST = range(1000, 1020), range(1100, 1140)
MAX_FRAMES, H_DETECT, TH_DETECT = 10, 6.0, 65.0


def random_view(rng):
    """A random camera pose whose image gives a drawn character height, plus a blur ratio. Independent of the layouts."""
    while True:
        x, dh, z = rng.uniform(-12, 12), rng.uniform(2.5, 8), rng.uniform(5, 45)
        r = np.array([x, dh, z])
        theta = np.degrees(np.arccos(z / np.linalg.norm(r)))
        if theta <= 65:
            break
    target = np.exp(rng.uniform(np.log(5), np.log(45)))
    aim = np.array([0, .5, z]) - np.array([x, .5 + dh, 0]) + rng.normal(0, .5, 3)
    f0 = Camera((x, .5 + dh, 0), tuple(aim), 40.0)
    def height(c):
        a = c.project(np.array([[0, .5 + PLATE["char_height"] / 2, z], [0, .5 - PLATE["char_height"] / 2, z]]))[0]
        return np.linalg.norm(a[0] - a[1])
    f = f0.f_px * target / height(f0)
    cam = Camera(f0.pos, f0.fwd, float(np.degrees(2 * np.arctan(960 / f))))
    return cam, z, theta, height(cam), rng.uniform(0, .3)


def random_crops(args):
    seed, n = args
    rng, R = np.random.default_rng(seed), Renderer(PLATE)
    X, Y, G = np.empty((n, 32, 140), np.uint8), np.empty((n, LENGTH), np.int64), np.empty((n, 3))
    for i in range(n):
        cam, z, th, h, br = random_view(rng)
        look = sample_look(rng)
        c, d = cam.project(np.array([[0, .5, z], [0, .5, z - .01]]))[0]
        v = (d - c) / max(np.linalg.norm(d - c), 1e-9) * br * h
        X[i] = 255 * R.crop(R.texture(look), plate_corners(cam, 0, .5, z, PLATE), v, rng,
                            defocus=rng.uniform(.5, .9), gain=rng.uniform(.8, 1.15))
        Y[i], G[i] = look.text, (h, th, br)
    return X, Y, G


def many(pool, base, total, chunk=5000):
    r = list(pool.map(random_crops, [(base + i, chunk) for i in range(total // chunk)]))
    return tuple(np.concatenate([a[k] for a in r]) for k in range(3))


def passages(args):
    """Render every attempted frame of one traffic stream for every distinct camera."""
    seed, cams = args
    veh = flow_traffic(ROAD, flow_vph=1000, speed_kmh=60, heavy_share=.10, per_lane=30, seed=seed)
    tracks = simulate(cams, veh, PLATE, CRIT)
    rng, R = np.random.default_rng(seed + 50_000), Renderer(PLATE)
    X, meta, truth = [], [], np.empty((len(veh), LENGTH), np.int64)
    for i, row in enumerate(tracks):
        look = sample_look(rng)
        truth[i], tex = look.text, R.texture(look)
        for c, tr in enumerate(row):
            defocus, gain = rng.uniform(.5, .9), rng.uniform(.8, 1.15)
            idx = np.flatnonzero((tr["visible"] >= .6) & (tr["h_px"] >= H_DETECT) & (tr["theta"] <= TH_DETECT))
            if len(idx) > MAX_FRAMES:
                idx = idx[np.linspace(0, len(idx) - 1, MAX_FRAMES).round().astype(int)]
            q = quality(tr, ReaderModel())
            for k in idx:
                z = tr["z"][k]
                a, b = cams[c].project(np.array([[veh.x[i], veh.plate_y[i], z],
                                                 [veh.x[i], veh.plate_y[i], z - veh.speed[i] * cams[c].exposure_s]]))[0]
                X.append((255 * R.crop(tex, plate_corners(cams[c], veh.x[i], veh.plate_y[i], z, PLATE), b - a, rng,
                                       tr["hidden"][k], defocus, gain)).astype(np.uint8))
                meta.append((i, c, tr["h_px"][k], tr["theta"][k], tr["blur"][k], tr["visible"][k], tr["ok"][k], q[k]))
    flags = np.array([[tr["ok"].sum() >= 3 for tr in row] for row in tracks])
    return seed, np.array(X, np.uint8), np.array(meta), truth, flags, veh.lane


def fit_surrogate(G, ok):
    """Maximum-likelihood fit of the seven constants of eq. (6) to per-character outcomes."""
    k = ok.sum(1)
    sg = lambda v: 1 / (1 + np.exp(-np.clip(v, -40, 40)))
    def nll(t):
        q = sg(t[6]) * sg((G[:, 0] - t[0]) / np.exp(t[1])) * sg((t[2] - G[:, 1]) / np.exp(t[3])) * sg((t[4] - G[:, 2]) / np.exp(t[5]))
        q = np.clip(q, 1e-5, 1 - 1e-5)
        return -(k * np.log(q) + (LENGTH - k) * np.log(1 - q)).mean()
    t0 = np.array([9, np.log(1.5), 45, np.log(5), .18, np.log(.04), 5.0])
    best = min((minimize(nll, t0 * s, method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000, xatol=1e-4, fatol=1e-8, adaptive=True))
                for s in (np.ones(7), np.array([.7, 1, 1.6, 1.3, 1.8, .6, 1]))), key=lambda r: r.fun)
    t = best.x
    return dict(h50=t[0], h_slope=np.exp(t[1]), theta50=t[2], theta_slope=np.exp(t[3]), blur50=t[4],
                blur_slope=np.exp(t[5]), p_peak=float(sg(t[6]))), float(best.fun), float(nll(t0))


def main():
    from lprs_twin import recogniser as rec
    T0 = time.time()
    say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
    model = ROOT / "models/recogniser.npz"
    pool = ProcessPoolExecutor(multiprocessing.cpu_count(), mp_context=multiprocessing.get_context("spawn"))
    if not model.exists() or "--retrain" in sys.argv:
        X, Y, _ = many(pool, 5000, N_TRAIN); say("training crops", X.shape)
        model.parent.mkdir(exist_ok=True)
        rec.save(rec.train(X, Y, log=say), model)
    p = rec.load(model)

    # --- E12 reader measurement on unseen plates and views
    X, Y, G = many(pool, 6000, N_MEASURE)
    chars, conf = rec.predict(p, X)
    ok = chars == Y
    rows = []
    for name, j, edges in (("char_height_px", 0, [5, 7, 9, 11, 13, 15, 18, 22, 30, 45]),
                           ("incidence_deg", 1, [0, 15, 25, 35, 45, 55, 65]), ("blur_ratio", 2, [0, .03, .06, .09, .12, .16, .2, .25, .3])):
        keep = np.ones(len(G), bool)                        # hold the other two factors inside the predicate
        if j != 0: keep &= G[:, 0] >= CRIT.h_min_px
        if j != 1: keep &= G[:, 1] <= CRIT.theta_max_deg
        if j != 2: keep &= G[:, 2] <= CRIT.blur_max_ratio
        for a, b in zip(edges[:-1], edges[1:]):
            m = keep & (G[:, j] >= a) & (G[:, j] < b)
            rows.append(dict(factor=name, low=a, high=b, n=int(m.sum()), char_accuracy=100 * ok[m].mean(), plate_accuracy=100 * ok[m].all(1).mean()))
    inside = (G[:, 0] >= CRIT.h_min_px) & (G[:, 1] <= CRIT.theta_max_deg) & (G[:, 2] <= CRIT.blur_max_ratio)
    for nm, m in (("meets R1, R2, R5", inside), ("fails at least one", ~inside)):
        rows.append(dict(factor=nm, low=np.nan, high=np.nan, n=int(m.sum()), char_accuracy=100 * ok[m].mean(), plate_accuracy=100 * ok[m].all(1).mean()))
    pd.DataFrame(rows).round(4).to_csv(OUT / "e12_reader_accuracy.csv", index=False)
    half = len(G) // 2
    fit, nll_fit, _ = fit_surrogate(G[:half], ok[:half])
    pd.DataFrame([dict(constant=k, assumed=getattr(ReaderModel(), k), fitted=v) for k, v in fit.items()]).round(5).to_csv(OUT / "e12_surrogate_fit.csv", index=False)
    json.dump(fit, open(OUT / "e12_surrogate_fit.json", "w"), indent=1)
    say("reader", pd.DataFrame(rows).tail(2).to_dict("records"), fit)

    # --- E13/E14 traffic streams
    lay = matched_layouts(ROAD)
    cams = []
    for cs in lay.values():
        for c in cs:
            if c not in cams: cams.append(c)
    data = {}
    for seed, X, meta, truth, flags, lane in pool.map(passages, [(s, cams) for s in list(VAL) + list(TEST)]):
        ch, cf = rec.predict(p, X)
        cf = np.clip(cf, 1e-6, 1)
        reads = [[[] for _ in cams] for _ in truth]
        for (i, c, *_r, q), a, b in zip(meta, ch, cf):
            reads[int(i)][int(c)].append((a, b, float(q)))
        data[seed] = (truth, reads, flags, lane, meta, (ch == truth[meta[:, 0].astype(int)]))
        if seed % 10 == 9: say("stream", seed, len(X))
    # frame level: does the predicate predict a correct plate?
    M = np.concatenate([data[s][4] for s in TEST]); K = np.concatenate([data[s][5] for s in TEST]).all(1)
    okf = M[:, 6] > 0
    pd.DataFrame([dict(frames="readable (R1-R5)", n=int(okf.sum()), plate_correct=100 * K[okf].mean()),
                  dict(frames="not readable, attempted", n=int((~okf).sum()), plate_correct=100 * K[~okf].mean())]).round(3).to_csv(OUT / "e13_frames.csv", index=False)
    rows, cover, per = [], [], {}
    for name, cs in lay.items():
        ids = [cams.index(c) for c in cs]
        fused = {}
        for s in list(VAL) + list(TEST):
            truth, reads = data[s][0], [[r[c] for c in ids] for r in data[s][1]]
            fused[s] = fuse_all(truth, reads)
        g = [100 * data[s][2][:, ids].any(1).mean() for s in TEST]
        for rule in fused[TEST[0]]:
            if rule == "AND (agreement)" and not name.startswith("Dual"):   # needs two views of the same lane
                continue
            thr = threshold_for_false_rate(np.concatenate([fused[s][rule][0] for s in VAL]), np.concatenate([fused[s][rule][1] for s in VAL]), .005)
            good, bad, raw, rawbad, lanes = [], [], [], [], []
            for s in TEST:
                sc, k = fused[s][rule]
                acc = sc >= max(thr, 0)
                good.append(100 * (acc & k).mean()); bad.append(100 * (acc & ~k).mean())
                raw.append(100 * k.mean()); rawbad.append(100 * (~k & (sc >= 0)).mean())
                lanes.append([100 * (acc & k)[data[s][3] == l].mean() for l in range(3)])
            per[(name, rule)] = np.array(good)
            a, b = seed_ci(good), seed_ci(bad)
            rows.append(dict(layout=name, rule=rule, threshold=thr, correct=a[0], correct_lo=a[1], correct_hi=a[2], **{"false": b[0], "false_lo": b[1], "false_hi": b[2]},
                             raw_correct=np.mean(raw), raw_false=np.mean(rawbad), lane1=np.mean(lanes, 0)[0], lane2=np.mean(lanes, 0)[1], lane3=np.mean(lanes, 0)[2],
                             geometric_coverage=np.mean(g)))
    pd.DataFrame(rows).round(6).to_csv(OUT / "e13_rendered_fusion.csv", index=False)
    diff = []
    for (name, rule), g in per.items():
        if rule != "CEF (proposed)" and name.startswith("Dual"):
            d = seed_ci(per[(name, "CEF (proposed)")] - g)
            diff.append(dict(layout=name, a="CEF (proposed)", b=rule, diff=d[0], lo=d[1], hi=d[2]))
    pd.DataFrame(diff).round(6).to_csv(OUT / "e13_rendered_paired.csv", index=False)
    # repeatability of errors: chance that a wrong character is repeated in the next frame / in the other camera
    same_cam, n1, same_other, n2 = 0, 0, 0, 0
    A, B = (cams.index(c) for c in lay["Dual partitioned"])
    for s in TEST:
        truth, reads = data[s][:2]
        for t, r in zip(truth, reads):
            for c in (A, B):
                f = [x[0] for x in r[c]]
                for u, v in zip(f[:-1], f[1:]):
                    w = u != t; n1 += w.sum(); same_cam += (w & (u == v)).sum()
            for u in (x[0] for x in r[A]):
                for v in (x[0] for x in r[B]):
                    w = u != t; n2 += w.sum(); same_other += (w & (u == v)).sum()
    pd.DataFrame([dict(pair="consecutive frames, same camera", wrong_characters=int(n1), repeated=100 * same_cam / n1),
                  dict(pair="frames from the two cameras", wrong_characters=int(n2), repeated=100 * same_other / n2)]).round(3).to_csv(OUT / "e14_error_repeat.csv", index=False)
    say("done")


if __name__ == "__main__":
    main()
