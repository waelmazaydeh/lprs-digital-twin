"""E16-E23: camera placement studies.   python python/run_placement.py [name ...]
E16 framing x limit   E17 zone search   E18 zone-optimised layouts   E19 paired layout tests
E20 installation errors   E21 traffic diagnostics   E22 exposure and light   E23 camera poses and candidate pool"""
import json, multiprocessing, sys, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from lprs_twin.geometry import Road, Camera, min_readable_distance, max_distance_by_resolution, max_readable_distance
from lprs_twin.traffic import flow_traffic, VEHICLE_CLASSES
from lprs_twin.readability import Criteria, simulate, read_flags, evaluate_track
from lprs_twin.layouts import matched_layouts, gantry, side
from lprs_twin.optimize import candidate_pool
from lprs_twin.stats import seed_ci, sign_flip_p, holm

PLATE = json.loads((ROOT / "configs/plates.json").read_text())["EU"]
ROAD, OUT, CRIT = Road(), ROOT / "results", Criteria()
TEST, TRAIN = range(20), range(200, 210)
NAMES = ["Gantry", "Right-side", "Left-side", "Dual-side", "Dual partitioned"]


def scene(seed, **kw):
    cfg = dict(flow_vph=1000, speed_kmh=60, heavy_share=0.10, per_lane=30)
    cfg.update(kw)
    return flow_traffic(ROAD, seed=seed, **cfg)


def flags(job):
    """(camera, criteria, seed, traffic options) -> readable flag of every passage and its lane."""
    cam, crit, seed, kw = job
    v = scene(seed, **kw)
    return read_flags(simulate([cam], v, PLATE, crit))[:, 0], v.lane


def coverage(pool, layouts, crit, seeds, **kw):
    """layout -> array (seeds, 4): lanes 1-3 and all passages, in percent."""
    cams = list({c for cs in layouts.values() for c in cs})
    jobs = [(c, crit, s, kw) for c in cams for s in seeds]
    res = dict(zip([(j[0], j[2]) for j in jobs], pool.map(flags, jobs, chunksize=4)))
    out = {}
    for n, cs in layouts.items():
        rows = []
        for s in seeds:
            got, lane = np.any([res[(c, s)][0] for c in cs], 0), res[(cs[0], s)][1]
            rows.append([100 * got[lane == l].mean() for l in range(3)] + [100 * got.mean()])
        out[n] = np.array(rows)
    return out


def summary(a):
    d = {}
    for j, k in enumerate(("lane1", "lane2", "lane3", "all")):
        d[k], d[k + "_lo"], d[k + "_hi"] = seed_ci(a[:, j])
    return d


def save(rows, name):
    pd.DataFrame(rows).round(6).to_csv(OUT / name, index=False)
    print(f"[{time.time() - T0:5.0f}s] {name} {len(rows)}", flush=True)


def window(cam, lane, crit, plate_y=0.5, speed=60 / 3.6):
    """Longitudinal interval in which one unobstructed car plate satisfies R1-R3 and R5, on a 1 cm grid."""
    from lprs_twin.traffic import Vehicles
    z = np.arange(3.0, 45.0, 0.01)
    v = Vehicles(np.array([lane]), np.array([ROAD.lane_centre(lane)]), np.zeros(1), np.array([45.0]), np.array([1.0]),
                 np.array([[4.5, 1.8, 1.5]]), np.array([plate_y]), np.array(["car"]))
    # the blur test needs the design speed, the grid needs unit speed: scale the exposure instead
    ok = evaluate_track(replace(cam, exposure_s=cam.exposure_s * speed), 0, v, 45.0 - z, PLATE, crit)["ok"]
    return (float(z[ok].min()), float(z[ok].max()), float(ok.sum() * 0.01)) if ok.any() else (np.nan, np.nan, 0.0)


def pose(cam):
    f = np.asarray(cam.fwd) / np.linalg.norm(cam.fwd)
    return dict(x=cam.pos[0], y=cam.pos[1], z=cam.pos[2], yaw_deg=float(np.degrees(np.arctan2(f[0], f[2]))),
                pitch_deg=float(np.degrees(np.arcsin(f[1]))), hfov_deg=cam.hfov_deg, f_px=float(cam.f_px))


def zone_of(cam):
    return cam.name.split("-z")[1].split("-L")[0] if "-z" in cam.name else "8-12"


def exp_framing(pool):
    """E16: every framing evaluated at every incidence limit. The diagonal is the re-framed study."""
    lim, rows, conf = (30, 35, 40, 45, 50), [], []
    for frame in lim:
        lay = matched_layouts(ROAD, theta_max=frame)
        for n, cs in lay.items():
            for c in cs:
                lanes = [int(k) - 1 for k in c.name.split("-L")[1].split("-")[0]]
                far = max(lanes, key=lambda l: abs(ROAD.lane_centre(l) - c.pos[0]))
                lat = abs(ROAD.lane_centre(far) - c.pos[0])
                a, b, w = window(c, far, Criteria(theta_max_deg=frame))
                conf.append(dict(limit=frame, layout=n, camera=c.name, zone=zone_of(c), lanes=" ".join(str(l + 1) for l in lanes), **pose(c),
                                 far_lane=far + 1, d_min=float(min_readable_distance(lat, 5.5, frame)),
                                 d_max_simple=float(max_distance_by_resolution(c.f_px, PLATE["char_height"], 15)),
                                 d_max_refined=max_readable_distance(c.f_px, PLATE["char_height"], 15, lat, 5.5),
                                 sim_start=a, sim_end=b, sim_window=w, frames=w / (60 / 3.6 / 30)))
        for th in lim:
            for n, a in coverage(pool, lay, Criteria(theta_max_deg=th), TEST).items():
                rows.append(dict(framed_for=frame, evaluated_at=th, layout=n, **summary(a)))
    save(rows, "e16_framing_limit.csv")
    save(conf, "e16_configurations.csv")


GRID = [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 28]


def framed(start, name, depth=8.0):
    every = [0, 1, 2]
    z = (float(start), float(start) + depth)
    r, l = side(ROAD, "right", z), side(ROAD, "left", z)
    return {"Gantry": gantry(ROAD, (float(start), float(start) + 4.0)), "Right-side": [r], "Left-side": [l], "Dual-side": [l, r],
            "Dual partitioned": [side(ROAD, "left", z, [0, 1]), side(ROAD, "right", z, [1, 2])]}[name]


def exp_zone(pool):
    """E17: coverage against the start of the design zone on training seeds, at two flows.
    E18: every layout with the start that was best on the training seeds, scored on the test seeds."""
    rows, best = [], {}
    for flow in (1000, 2000):
        for n in NAMES:
            cov = {g: coverage(pool, {n: framed(g, n)}, CRIT, TRAIN, flow_vph=flow)[n] for g in GRID}
            for g, a in cov.items():
                rows.append(dict(flow_vph=flow, layout=n, zone_start=g, **summary(a)))
            if flow == 1000:
                best[n] = max(GRID, key=lambda g: (round(cov[g][:, 3].mean(), 6), -g))
    save(rows, "e17_zone_start.csv")
    json.dump(best, open(OUT / "e18_selected_zones.json", "w"), indent=1)
    lay = {n: framed(best[n], n) for n in NAMES}
    rows, conf = [], []
    for cond, crit, kw in (("default", CRIT, {}), ("2000 veh/h/lane", CRIT, dict(flow_vph=2000)), ("30 % heavy", CRIT, dict(heavy_share=.3)),
                           ("120 km/h", CRIT, dict(speed_kmh=120)), ("18 px characters", Criteria(h_min_px=18), {}), ("30 deg limit", Criteria(theta_max_deg=30), {})):
        for n, a in coverage(pool, lay, crit, TEST, **kw).items():
            rows.append(dict(condition=cond, layout=n, zone_start=best[n], **summary(a)))
    save(rows, "e18_optimised.csv")
    for n in NAMES:
        for c in lay[n]:
            conf.append(dict(layout=n, camera=c.name, zone_start=best[n], **pose(c)))
    save(conf, "e18_configurations.csv")


def exp_paired(pool):
    """E19: paired differences between layouts over seeds, sign-flip test, Holm correction within each family of ten."""
    best = json.load(open(OUT / "e18_selected_zones.json"))
    rows = []
    for fam, lay in (("angle-limited framing", matched_layouts(ROAD)), ("optimised framing", {n: framed(best[n], n) for n in NAMES})):
        cov = coverage(pool, lay, CRIT, TEST)
        part = []
        for a, b in combinations(NAMES, 2):
            d = cov[a][:, 3] - cov[b][:, 3]
            m, lo, hi = seed_ci(d)
            part.append(dict(family=fam, a=a, b=b, diff=m, lo=lo, hi=hi, p=sign_flip_p(d)))
        for r, q in zip(part, holm([r["p"] for r in part])):
            rows.append({**r, "p_holm": q})
    save(rows, "e19_paired_layouts.csv")


def perturbed(job):
    """One installation draw: one traffic stream seen by perturbed cameras. Common random numbers across layouts."""
    lay, kind, level, draw = job
    rng = np.random.default_rng(700_000 + draw)
    v = scene(300 + draw)
    n = len(v)
    veh_z, yaw_z, tilt_z = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    side_z = {}
    for k in ("left", "right", "gantry-L1", "gantry-L2", "gantry-L3"):
        side_z[k] = rng.normal(size=6)
    on = lambda k: level[k] if kind == "combined" else (level if kind == k else 0.0)
    v = replace(v, x=v.x + on("vehicle offset (m)") * veh_z)
    if on("plate yaw and tilt (deg)"):
        v = replace(v, plate_yaw_deg=on("plate yaw and tilt (deg)") * yaw_z, plate_tilt_deg=on("plate yaw and tilt (deg)") * tilt_z)
    out = {}
    for name, cs in lay.items():
        got = []
        for c in cs:
            e = side_z[c.name if c.name.startswith("gantry") else c.name.split("-")[0]]
            f = np.asarray(c.fwd) / np.linalg.norm(c.fwd)
            yaw = np.arctan2(f[0], f[2]) + np.radians(on("aim yaw and pitch (deg)") * e[0])
            pit = np.arcsin(f[1]) + np.radians(on("aim yaw and pitch (deg)") * e[1])
            q = replace(c, pos=(c.pos[0] + on("lateral position (m)") * e[2], c.pos[1] + on("mounting height (m)") * e[3], c.pos[2]),
                        fwd=(np.sin(yaw) * np.cos(pit), np.sin(pit), np.cos(yaw) * np.cos(pit)), roll_deg=float(on("roll (deg)") * e[4]),
                        k1=float(on("distortion k1")))
            got.append(read_flags(simulate([q], v, PLATE, CRIT))[:, 0])
        out[name] = 100 * np.any(got, 0).mean()
    return out


def exp_installation(pool, draws=100):
    """E20: installation and mounting errors. Values are standard deviations except distortion, which is a fixed coefficient."""
    best = json.load(open(OUT / "e18_selected_zones.json"))
    lay = matched_layouts(ROAD)
    lay = {"Gantry": lay["Gantry"], "Right-side": lay["Right-side"], "Right-side, optimised zone": framed(best["Right-side"], "Right-side"),
           "Dual-side": lay["Dual-side"], "Dual partitioned": lay["Dual partitioned"]}
    cases = [("none", 0.0)]
    for k, vals in (("lateral position (m)", (.25, .5)), ("mounting height (m)", (.25, .5)), ("aim yaw and pitch (deg)", (.25, .5, 1.0)), ("roll (deg)", (2.0, 5.0)),
                    ("vehicle offset (m)", (.2, .4)), ("plate yaw and tilt (deg)", (2.0, 5.0)), ("distortion k1", (-.1, -.3))):
        cases += [(k, x) for x in vals]
    small = {"lateral position (m)": .1, "mounting height (m)": .1, "aim yaw and pitch (deg)": .25, "roll (deg)": 1.0, "vehicle offset (m)": .2, "plate yaw and tilt (deg)": 2.0, "distortion k1": -.1}
    large = {"lateral position (m)": .25, "mounting height (m)": .25, "aim yaw and pitch (deg)": .5, "roll (deg)": 2.0, "vehicle offset (m)": .4, "plate yaw and tilt (deg)": 5.0, "distortion k1": -.1}
    rows = []
    for tag, k, x in [("", *c) for c in cases] + [("careful", "combined", small), ("rough", "combined", large)]:
        r = pd.DataFrame(list(pool.map(perturbed, [(lay, k, x, d) for d in range(draws)], chunksize=2)))
        for n in lay:
            m, lo, hi = seed_ci(r[n])
            rows.append(dict(error=k + (f" ({tag})" if tag else ""), level=x if not isinstance(x, dict) else np.nan, layout=n, mean=m, lo=lo, hi=hi, p05=float(np.percentile(r[n], 5)), worst=float(r[n].min())))
    save(rows, "e20_installation.csv")


def exp_traffic(pool):
    """E21: what the generator actually produces."""
    rows = []
    for flow, kmh, heavy in ((1000, 60, .1), (500, 60, .1), (1500, 60, .1), (2000, 60, .1), (1000, 30, .1), (1000, 120, .1), (1000, 60, .3)):
        gaps, heads, cls = [], [], []
        for s in TEST:
            v = scene(s, flow_vph=flow, speed_kmh=kmh, heavy_share=heavy)
            cls += list(v.cls)
            for l in range(3):
                i = np.flatnonzero(v.lane == l)
                h = np.diff(v.t_enter[i])
                heads += list(h); gaps += list(h * v.speed[i][0] - v.size[i][:-1, 0])
        cls = np.array(cls)
        rows.append(dict(flow_vph=flow, speed_kmh=kmh, heavy_share=heavy, vehicles=len(cls), **{c: 100 * (cls == c).mean() for c in VEHICLE_CLASSES},
                         mean_headway_s=np.mean(heads), realised_flow=3600 / np.mean(heads), gap_min=np.min(gaps), gap_p05=np.percentile(gaps, 5), gap_median=np.median(gaps),
                         gap_below_5m=100 * np.mean(np.array(gaps) < 5)))
    save(rows, "e21_traffic.csv")


def exp_light(pool):
    """E22: longest exposure that meets R5 inside each readable window, and the plate illuminance needed for it.
    Signal electrons of white paper: N = E rho T t A QE K / (4 F^2 (1+m)^2), K = 4.09e15 photons per lm s at 555 nm.
    Contrast-to-noise ratio of a stroke: (N_w - N_b) / sqrt(N_w + s_r^2)."""
    rho_w, rho_b, T, F, QE, A, K, read = .70, .05, .80, 4.0, .60, (2.9e-6) ** 2, 4.09e15, 3.0
    rows = []
    lay = matched_layouts(ROAD)
    cams = {"Gantry": (lay["Gantry"][1], 1), "Single pole, far lane": (lay["Right-side"][0], 0), "Partitioned, far lane": (lay["Dual partitioned"][1], 1)}
    for n, (c, lane) in cams.items():
        for kmh in (60, 90, 120):
            v = kmh / 3.6
            for den in (500, 1000, 2000, 4000, 8000):
                a, b, w = window(replace(c, exposure_s=1 / den), lane, CRIT, speed=v)
                t = 1 / den
                k = A * QE * K * T * t / (4 * F ** 2)
                need = lambda cnr: next((E for E in np.geomspace(1, 1e7, 20001) if E * k * (rho_w - rho_b) / np.sqrt(E * k * rho_w + read ** 2) >= cnr), np.nan)
                rows.append(dict(camera=n, speed_kmh=kmh, exposure=f"1/{den}", window_m=w, frames=w / (v / 30), lux_cnr5=need(5), lux_cnr10=need(10), lux_cnr20=need(20)))
    save(rows, "e22_light.csv")


def exp_poses(pool):
    """E23: poses of every camera in the five layouts and the full candidate pool of the greedy search."""
    save([dict(layout=n, camera=c.name, zone=zone_of(c), **pose(c)) for n, cs in matched_layouts(ROAD).items() for c in cs], "e23_layout_poses.csv")
    save([dict(camera=c.name, **pose(c)) for c in candidate_pool(ROAD)], "e23_candidate_pool.csv")


if __name__ == "__main__":
    T0 = time.time()
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(multiprocessing.cpu_count()) as pool:
        for w in sys.argv[1:] or ["poses", "traffic", "light", "framing", "zone", "paired", "installation"]:
            globals()["exp_" + w](pool)
