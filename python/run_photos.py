"""E24-E27: photographs of real plates read by an independently trained recogniser.
    python python/run_photos.py /path/to/benchmarks        (git clone https://github.com/openalpr/benchmarks)
The photographs are not redistributed with this package. No parameter of the recogniser or of the fusion rules is tuned on
them; acceptance thresholds are cross-fitted between two halves of the plates."""
import glob, json, multiprocessing, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from lprs_twin.external_ocr import read, apply_br_syntax, SYMBOLS
from lprs_twin.fusion import RULES, fuse_all, threshold_for_false_rate
from lprs_twin.geometry import Road
from lprs_twin.layouts import matched_layouts
from lprs_twin.ocr_surrogate import ReaderModel, quality
from lprs_twin.readability import Criteria, simulate
from lprs_twin.rendering import PhotoRenderer, Renderer, sample_look, plate_corners
from lprs_twin.stats import wilson
from lprs_twin.traffic import flow_traffic
import run_rendered as rr

PLATES = json.loads((ROOT / "configs/plates.json").read_text())
BR, EU, ROAD, OUT, CRIT = PLATES["BR"], PLATES["EU"], Road(), ROOT / "results", Criteria()
DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "benchmarks") / "endtoend"
MIN_PLATE_PX = 60               # native plate height needed to serve as a texture
N_VIEWS, N_STREAMS = 12_000, 12
BINS = {"char_height_px": [5, 7, 9, 11, 13, 15, 18, 22, 30, 45], "incidence_deg": [0, 15, 25, 35, 45, 55, 65], "blur_ratio": [0, .03, .06, .09, .12, .16, .2, .25, .3]}


def load(region):
    out = []
    for f in sorted(glob.glob(str(DATA / region / "*.txt"))):
        t = open(f).read().split("\t")
        im = cv2.imread(str(DATA / region / t[0]))
        x, y, w, h = map(int, t[1:5])
        text = "".join(c for c in t[5].strip().upper() if c in SYMBOLS)
        out.append((im[max(y, 0):y + h, max(x, 0):x + w], text))
    return out


def textures():
    return [(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), np.array([SYMBOLS.index(k) for k in t])) for c, t in load("br") if c.shape[0] >= MIN_PLATE_PX and len(t) == 7]


def bgr(a):
    return cv2.cvtColor((np.clip(a, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def br_text(rng):
    return np.r_[rng.integers(10, 36, 3), rng.integers(0, 10, 4)]


def views(job):
    """Random camera poses (as in run_rendered.py) applied to a photograph or to a drawn plate of the same format."""
    seed, n, kind = job
    rng, tex = np.random.default_rng(seed), textures()
    drawn = Renderer(BR, out=(192, 64))
    rows, crops, truth = [], [], []
    for _ in range(n):
        j = int(rng.integers(len(tex)))
        cam, z, th, h, br = rr.random_view(rng)
        scale = BR["char_height"] / EU["char_height"]
        c, d = cam.project(np.array([[0, .5, z], [0, .5, z - .01]]))[0]
        h *= scale                                     # random_view sizes an EU character
        v = (d - c) / max(np.linalg.norm(d - c), 1e-9) * br * h
        if kind == "photo":
            R, t = PhotoRenderer(BR, tex[j][0]), tex[j][1]
            im = R.crop(R.tex, plate_corners(cam, 0, .5, z, BR), v, rng, defocus=rng.uniform(.5, .9), gain=rng.uniform(.8, 1.15))
        else:
            t = br_text(rng)
            im = drawn.crop(drawn.texture(sample_look(rng, t)), plate_corners(cam, 0, .5, z, BR), v, rng, defocus=rng.uniform(.5, .9), gain=rng.uniform(.8, 1.15))
        crops.append(bgr(im)); truth.append(t); rows.append((j if kind == "photo" else -1, h, th, br))
    ok = []
    for (a, _), t in zip(read(crops), truth):
        a = apply_br_syntax(a)
        ok.append([False] * 7 if a is None else list(a == t))
    return np.array(rows), np.array(ok)


def stream(job):
    seed, cams = job
    veh = flow_traffic(ROAD, flow_vph=1000, speed_kmh=60, heavy_share=.10, per_lane=30, seed=seed)
    tracks, tex = simulate(cams, veh, BR, CRIT), textures()
    rng = np.random.default_rng(seed + 90_000)
    which = np.concatenate([rng.permutation(len(tex)) for _ in range(len(veh) // len(tex) + 1)])[:len(veh)]
    crops, meta = [], []
    for i, row in enumerate(tracks):
        R = PhotoRenderer(BR, tex[which[i]][0])
        for c, tr in enumerate(row):
            defocus, gain = rng.uniform(.5, .9), rng.uniform(.8, 1.15)
            idx = np.flatnonzero((tr["visible"] >= .6) & (tr["h_px"] >= rr.H_DETECT) & (tr["theta"] <= rr.TH_DETECT))
            if len(idx) > rr.MAX_FRAMES:
                idx = idx[np.linspace(0, len(idx) - 1, rr.MAX_FRAMES).round().astype(int)]
            q = quality(tr, ReaderModel())
            for k in idx:
                z = tr["z"][k]
                a, b = cams[c].project(np.array([[veh.x[i], veh.plate_y[i], z], [veh.x[i], veh.plate_y[i], z - veh.speed[i] * cams[c].exposure_s]]))[0]
                crops.append(bgr(R.crop(R.tex, plate_corners(cams[c], veh.x[i], veh.plate_y[i], z, BR), b - a, rng, tr["hidden"][k], defocus, gain)))
                meta.append((i, c, float(q[k]), bool(tr["ok"][k])))
    reads, frames = [[[] for _ in cams] for _ in range(len(veh))], []
    for (i, c, q, good), (a, p) in zip(meta, read(crops)):
        s = apply_br_syntax(a)
        frames.append((good, s is not None and (s == tex[which[i]][1]).all()))
        if s is not None:                              # a read that breaks the seven-symbol format is discarded for every rule
            reads[i][c].append((s, np.clip(p, 1e-6, 1), q))
    return which, reads, np.array([tex[j][1] for j in which]), np.array([[tr["ok"].sum() >= 3 for tr in row] for row in tracks]), frames


def cluster_ci(values, cluster, n_boot=4000, seed=0):
    """Percent mean with a 95 % bootstrap interval that resamples plates, because a photograph is reused."""
    ids = np.unique(cluster)
    s, n = np.array([values[cluster == k].sum() for k in ids]), np.array([(cluster == k).sum() for k in ids])
    b = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    r = 100 * s[b].sum(1) / n[b].sum(1)
    return 100 * values.mean(), *np.percentile(r, [2.5, 97.5])


def main():
    T0 = time.time()
    say = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)
    pool = ProcessPoolExecutor(multiprocessing.cpu_count(), mp_context=multiprocessing.get_context("spawn"))
    if "--streams" not in sys.argv:
        single_views(pool, say)
    streams(pool, say)


def single_views(pool, say):
    # E24: photographs as they are
    fold = str.maketrans("O I".replace(" ", ""), "01")
    rows = []
    for reg, name in (("eu", "Europe"), ("us", "North America"), ("br", "Brazil")):
        d = load(reg)
        got = ["".join(SYMBOLS[k] for k in a) for a, _ in read([c for c, _ in d])]
        ex = np.array([g == t for g, (_, t) in zip(got, d)]); fo = np.array([g.translate(fold) == t.translate(fold) for g, (_, t) in zip(got, d)])
        r = dict(subset=name, plates=len(d), median_plate_px=float(np.median([c.shape[0] for c, _ in d])), exact=100 * ex.mean(), folded=100 * fo.mean())
        r["exact_lo"], r["exact_hi"] = wilson(int(ex.sum()), len(ex))
        r["folded_lo"], r["folded_hi"] = wilson(int(fo.sum()), len(fo))
        if reg == "br":
            sy = np.array([(lambda z: z is not None and "".join(SYMBOLS[k] for k in z) == t)(apply_br_syntax([SYMBOLS.index(k) for k in g])) for g, (_, t) in zip(got, d)])
            r["syntax"] = 100 * sy.mean(); r["syntax_lo"], r["syntax_hi"] = wilson(int(sy.sum()), len(sy))
        rows.append(r)
    pd.DataFrame(rows).round(3).to_csv(OUT / "e24_photos_native.csv", index=False); say(rows)
    # E25: controlled views
    rows, fits, ntex = [], [], len(textures())
    for kind in ("photo", "drawn"):
        r = list(pool.map(views, [(8000 + k + (500 if kind == "drawn" else 0), 500, kind) for k in range(N_VIEWS // 500)]))
        G, ok = np.concatenate([a for a, _ in r]), np.concatenate([b for _, b in r])
        full = ok.all(1)
        lim = {"char_height_px": G[:, 1] >= CRIT.h_min_px, "incidence_deg": G[:, 2] <= CRIT.theta_max_deg, "blur_ratio": G[:, 3] <= CRIT.blur_max_ratio}
        for j, (f, e) in enumerate(BINS.items()):
            keep = np.all([m for k, m in lim.items() if k != f], 0)
            for a, b in zip(e[:-1], e[1:]):
                m = keep & (G[:, j + 1] >= a) & (G[:, j + 1] < b)
                if m.sum() >= 20:
                    p = cluster_ci(full[m], G[m, 0] if kind == "photo" else np.arange(m.sum()))
                    rows.append(dict(texture=kind, factor=f, low=a, high=b, n=int(m.sum()), plate_accuracy=p[0], lo=p[1], hi=p[2], char_accuracy=100 * ok[m].mean()))
        m = np.all(list(lim.values()), 0)
        for nm, k in (("meets R1, R2, R5", m), ("fails at least one", ~m)):
            p = cluster_ci(full[k], G[k, 0] if kind == "photo" else np.arange(k.sum()))
            rows.append(dict(texture=kind, factor=nm, low=np.nan, high=np.nan, n=int(k.sum()), plate_accuracy=p[0], lo=p[1], hi=p[2], char_accuracy=100 * ok[k].mean()))
        fit, *_ = rr.fit_surrogate(G[:, 1:], ok)
        fits += [dict(texture=kind, constant=k, fitted=v) for k, v in fit.items()]
        say(kind, ntex, rows[-2:], fit)
    pd.DataFrame(rows).round(3).to_csv(OUT / "e25_photo_views.csv", index=False)
    pd.DataFrame(fits).round(5).to_csv(OUT / "e25_photo_fit.csv", index=False)


def streams(pool, say):
    """E26/E27: photographs carried by the simulated traffic."""
    ntex = len(textures())
    lay = matched_layouts(ROAD)
    cams = []
    for cs in lay.values():
        cams += [c for c in cs if c not in cams]
    D = list(pool.map(stream, [(1200 + s, cams) for s in range(N_STREAMS)]))
    fr = np.array([f for d in D for f in d[4]], bool)
    pd.DataFrame([dict(frames="readable (R1-R5)", n=int(fr[:, 0].sum()), plate_correct=100 * fr[fr[:, 0], 1].mean()),
                  dict(frames="not readable, attempted", n=int((~fr[:, 0]).sum()), plate_correct=100 * fr[~fr[:, 0], 1].mean())]).round(3).to_csv(OUT / "e26_photo_frames.csv", index=False)
    who = np.concatenate([d[0] for d in D]); half = np.random.default_rng(77).permutation(ntex)[: ntex // 2]
    A = np.isin(who, half)
    rows, keepall = [], {}
    for name, cs in lay.items():
        ids = [cams.index(c) for c in cs]
        parts = [fuse_all(d[2], [[r[c] for c in ids] for r in d[1]]) for d in D]
        geo = np.concatenate([d[3][:, ids].any(1) for d in D])
        for rule in RULES:
            if rule == "AND (agreement)" and not name.startswith("Dual"):
                continue
            sc, ok = np.concatenate([p[rule][0] for p in parts]), np.concatenate([p[rule][1] for p in parts])
            for target in (.005, .02, None):
                acc = sc >= 0
                if target is not None:                 # threshold from one half of the plates, applied to the other half
                    acc = np.where(A, sc >= threshold_for_false_rate(sc[~A], ok[~A], target), sc >= threshold_for_false_rate(sc[A], ok[A], target)) & (sc >= 0)
                g, b = cluster_ci(acc & ok, who), cluster_ci(acc & ~ok, who)
                keepall[(name, rule, target)] = acc & ok
                rows.append(dict(layout=name, rule=rule, target=target if target is not None else "none", correct=g[0], correct_lo=g[1], correct_hi=g[2], **{"false": b[0], "false_lo": b[1], "false_hi": b[2]}, geometric_coverage=100 * geo.mean()))
    pd.DataFrame(rows).round(4).to_csv(OUT / "e26_photo_fusion.csv", index=False)
    rows = []
    for (name, rule, target), g in keepall.items():
        if name.startswith("Dual") and rule != "CEF (proposed)":
            d = keepall[(name, "CEF (proposed)", target)].astype(float) - g
            m = cluster_ci(d, who)
            rows.append(dict(layout=name, target=target if target is not None else "none", a="CEF (proposed)", b=rule, diff=m[0], lo=m[1], hi=m[2]))
    pd.DataFrame(rows).round(4).to_csv(OUT / "e27_photo_paired.csv", index=False)
    say("passages", len(who), "plates", ntex, "frames", len(fr))


if __name__ == "__main__":
    main()
