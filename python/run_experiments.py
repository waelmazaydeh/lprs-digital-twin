"""Run every experiment in the paper:  python python/run_experiments.py   (writes results/*.csv)."""
import json, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from lprs_twin.geometry import Road, min_readable_distance
from lprs_twin.traffic import flow_traffic, legacy_traffic, _pack
from lprs_twin.readability import Criteria, simulate, read_flags
from lprs_twin.layouts import original_layouts, matched_layouts, side
from lprs_twin.ocr_surrogate import read_tracks, ReaderModel
from lprs_twin.fusion import fuse_all, threshold_for_false_rate
from lprs_twin.optimize import candidate_pool, coverage_matrix, greedy
from lprs_twin.stats import seed_ci

PLATES = {k: v for k, v in json.loads((ROOT / "configs/plates.json").read_text()).items() if k[0] != "_"}
ROAD, OUT = Road(), ROOT / "results"
SEEDS = range(20)
CRIT = Criteria()


def evaluate(layouts, make_scene, plate, crit, seeds=SEEDS, zone=None):
    """One row per layout: per-lane and overall read rates (mean and 95 % CI over seeds)."""
    scenes = [make_scene(s) for s in seeds]
    rows, cache = [], {}
    for name, cams in layouts.items():
        per = []
        for s, v in enumerate(scenes):
            cols = []
            for c in cams:
                if (c, s) not in cache:
                    cache[(c, s)] = read_flags(simulate([c], v, plate, crit, zone=zone))[:, 0]
                cols.append(cache[(c, s)])
            got = np.any(cols, axis=0)
            per.append([100 * got[v.lane == l].mean() for l in range(ROAD.n_lanes)] + [100 * got.mean()])
        per = np.array(per)
        row = {"layout": name}
        for j, key in enumerate(["lane1", "lane2", "lane3", "all"]):
            row[key], row[key + "_lo"], row[key + "_hi"] = seed_ci(per[:, j])
        rows.append(row)
    return rows


def base_scene(seed, **kw):
    cfg = dict(flow_vph=1000, speed_kmh=60, heavy_share=0.10, per_lane=30)
    cfg.update(kw)
    return flow_traffic(ROAD, seed=seed, **cfg)


def save(rows, name):
    pd.DataFrame(rows).round(6).to_csv(OUT / name, index=False)
    print(name, len(rows), f"{time.time()-T0:.0f}s", flush=True)


def exp_angle_definition():
    """E1: fixed 8-12 m zone, legacy traffic, optical-axis angle versus line-of-sight angle."""
    rows = []
    for mode in ("axis", "los"):
        crit = Criteria(angle_mode=mode, h_min_px=8.0)
        for r in evaluate(original_layouts(ROAD), lambda s: legacy_traffic(ROAD, seed=s), PLATES["EU"], crit, zone=(8, 12)):
            rows.append({"angle_mode": mode, **r})
    save(rows, "e1_angle_definition.csv")


def exp_feasibility():
    rows = []
    for th in (30, 35, 40, 45):
        for h in (6.0, 8.0):
            for name, lat in (("near", 2.75), ("middle", 6.25), ("far", 9.75)):
                rows.append({"theta_max": th, "height": h, "lane": name, "lateral": lat,
                             "d_min": float(min_readable_distance(lat, h - 0.5, th))})
    save(rows, "e2_feasibility.csv")


def exp_main():
    lay = matched_layouts(ROAD)
    save(evaluate(lay, base_scene, PLATES["EU"], CRIT), "e3_matched_layouts.csv")
    save([{"layout": n, "camera": c.name, "hfov_deg": c.hfov_deg, "f_px": float(c.f_px)}
          for n, cs in lay.items() for c in cs], "e3_cameras.csv")


def exp_sweeps():
    lay = matched_layouts(ROAD)
    rows = []
    for key, values in (("flow_vph", [500, 1000, 1500, 2000]), ("heavy_share", [0.0, 0.1, 0.2, 0.3]),
                        ("speed_kmh", [30, 60, 90, 120])):
        for val in values:
            for r in evaluate(lay, lambda s: base_scene(s, **{key: val}), PLATES["EU"], CRIT):
                rows.append({"factor": key, "value": val, **r})
    save(rows, "e4_traffic_sweeps.csv")


def exp_sensor():
    rows = []
    for res_name, res in (("Full HD", (1920, 1080)), ("4K", (3840, 2160))):
        lay = matched_layouts(ROAD, res=res)
        for h in (10, 12, 15, 18, 22):
            for r in evaluate(lay, base_scene, PLATES["EU"], Criteria(h_min_px=h), seeds=SEEDS):
                rows.append({"resolution": res_name, "h_min_px": h, **r})
    save(rows, "e5_resolution_charheight.csv")
    rows = []
    for th in (30, 35, 40, 45, 50):
        lay = matched_layouts(ROAD, theta_max=th)
        for r in evaluate(lay, base_scene, PLATES["EU"], Criteria(theta_max_deg=th), seeds=SEEDS):
            rows.append({"theta_max": th, **r})
    save(rows, "e6_angle_limit.csv")


def exp_plates():
    lay = matched_layouts(ROAD)
    rows = []
    for name, plate in PLATES.items():
        for r in evaluate(lay, base_scene, plate, CRIT, seeds=SEEDS):
            rows.append({"plate": name, "char_height_m": plate["char_height"], **r})
    save(rows, "e7_plate_formats.csv")


def exp_fusion():
    """E8: fusion rules with the stochastic reader. The rules were frozen before these seeds were first used:
    thresholds come from validation seeds 1000-1019 and the scores from test seeds 1100-1139."""
    val, test = range(1000, 1020), range(1100, 1140)
    lay = matched_layouts(ROAD)
    rows, per_seed = [], {}
    for lname in ("Dual-side", "Dual partitioned"):
        cams = lay[lname]
        cache = {}
        for seed in list(val) + list(test):
            cache[seed] = simulate(cams, base_scene(seed), PLATES["EU"], CRIT)
        variants = [("nominal", ReaderModel()), ("correlated errors x3", ReaderModel(systematic=0.09)),
                    ("over-confident", ReaderModel(conf_temp=2.5, conf_noise=1.0))]
        if (OUT / "e12_surrogate_fit.json").exists():        # constants fitted by run_rendered.py
            variants.append(("fitted constants", ReaderModel(**json.loads((OUT / "e12_surrogate_fit.json").read_text()))))
        for variant, model in variants:
            fused = {}
            for seed, tr in cache.items():
                truth, reads = read_tracks(tr, seed=seed, model=model)
                fused[seed] = fuse_all(truth, reads)
                for c in range(len(cams)):
                    fused[seed][f"Single camera {c+1}"] = fuse_all(truth, [[r[c]] for r in reads])["Confidence-weighted"]
            names = list(fused[test[0]])
            for rule in names:
                vs = np.concatenate([fused[s][rule][0] for s in val])
                vc = np.concatenate([fused[s][rule][1] for s in val])
                thr = threshold_for_false_rate(vs, vc, 0.005)
                good, bad, rg, rb = [], [], [], []
                for s in test:
                    sc, ok = fused[s][rule]
                    acc = sc >= thr
                    good.append(100 * (acc & ok).mean())
                    bad.append(100 * (acc & ~ok & (sc >= 0)).mean())
                    rg.append(100 * ok.mean())
                    rb.append(100 * (~ok & (sc >= 0)).mean())
                per_seed[(lname, variant, rule)] = np.array(good)
                g, b = seed_ci(good), seed_ci(bad)
                rows.append({"layout": lname, "reader": variant, "rule": rule, "threshold": thr,
                             "correct": g[0], "correct_lo": g[1], "correct_hi": g[2],
                             "false": b[0], "false_lo": b[1], "false_hi": b[2],
                             "raw_correct": np.mean(rg), "raw_false": np.mean(rb)})
    save(rows, "e8_fusion.csv")
    diff = []
    for (ln, var, rule), g in per_seed.items():
        if rule.startswith("Single"):
            continue
        if rule in ("CEF (proposed)", "AND (agreement)"):
            continue
        for ref in ("CEF (proposed)", "AND (agreement)"):
            d = seed_ci(per_seed[(ln, var, ref)] - g)
            diff.append({"layout": ln, "reader": var, "a": ref, "b": rule, "diff": d[0], "lo": d[1], "hi": d[2]})
    for (ln, var, rule), g in per_seed.items():
        if rule == "CEF (proposed)":
            d = seed_ci(g - per_seed[(ln, var, "AND (agreement)")])
            diff.append({"layout": ln, "reader": var, "a": rule, "b": "AND (agreement)", "diff": d[0], "lo": d[1], "hi": d[2]})
    save(diff, "e8_fusion_paired.csv")


def exp_gap():
    """E10: queue of cars with a fixed bumper gap (occlusion by the vehicle in front)."""
    lay = matched_layouts(ROAD)
    lay = {k: lay[k] for k in ("Gantry", "Dual-side", "Dual partitioned")}
    lay["Single long-range"] = [side(ROAD, "left", (20, 28))]
    rows = []
    for gap in (1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0):
        def scene(seed, gap=gap):
            v = 8.0
            step = (4.5 + gap) / v
            phase = np.random.default_rng(seed).uniform(0, step, ROAD.n_lanes)
            veh = _pack([(l, phase[l] + k * step, 60.0, v, "car") for l in range(ROAD.n_lanes) for k in range(30)], ROAD)
            return veh
        for r in evaluate(lay, scene, PLATES["EU"], CRIT, seeds=SEEDS):
            rows.append({"gap_m": gap, **r})
    save(rows, "e10_gap.csv")


def exp_exposure():
    """E11: exposure time against speed."""
    lay = matched_layouts(ROAD)
    lay = {k: lay[k] for k in ("Gantry", "Dual partitioned")}
    rows = []
    for denom in (1000, 2000, 4000, 8000):
        cams = {k: [replace(c, exposure_s=1.0 / denom) for c in cs] for k, cs in lay.items()}
        for kmh in (30, 60, 90, 120):
            for r in evaluate(cams, lambda s: base_scene(s, speed_kmh=kmh), PLATES["EU"], CRIT, seeds=SEEDS):
                rows.append({"exposure": f"1/{denom}", "speed_kmh": kmh, **r})
    save(rows, "e11_exposure.csv")


def exp_optimize():
    """E9: greedy selection on training seeds, scored on unseen test seeds."""
    pool = candidate_pool(ROAD)
    train = [base_scene(s) for s in range(200, 204)]
    cover = coverage_matrix(pool, train, PLATES["EU"], CRIT)
    lane = np.concatenate([v.lane for v in train])
    chosen = greedy(cover, lane, 4)
    rows = []
    for k in range(1, len(chosen) + 1):
        cams = [pool[i] for i in chosen[:k]]
        r = evaluate({f"Greedy K={k}": cams}, base_scene, PLATES["EU"], CRIT)[0]
        rows.append({"K": k, "added_camera": cams[-1].name, "pool_size": len(pool), **r})
    save(rows, "e9_greedy.csv")


if __name__ == "__main__":
    T0 = time.time()
    OUT.mkdir(exist_ok=True)
    wanted = sys.argv[1:] or ["angle_definition", "feasibility", "main", "sweeps", "sensor", "plates", "fusion", "optimize", "gap", "exposure"]
    for w in wanted:
        globals()["exp_" + w]()
