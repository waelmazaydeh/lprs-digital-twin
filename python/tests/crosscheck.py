"""Cross-language check: the C# core must reproduce the Python reference on random cases."""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from lprs_twin.geometry import Road
from lprs_twin.traffic import flow_traffic
from lprs_twin.layouts import matched_layouts
from lprs_twin.readability import Criteria, evaluate_track, frame_times, simulate
from lprs_twin.ocr_surrogate import read_tracks
from lprs_twin.fusion import RULES

A = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
road = Road()
plate = {"width": 0.52, "height": 0.11, "char_height": 0.077}
veh = flow_traffic(road, flow_vph=2000, heavy_share=0.3, per_lane=15, seed=7)
layouts = matched_layouts(road)
cams = [c for cs in layouts.values() for c in cs]
rng = np.random.default_rng(1)
lines, expect = [], []
while len(expect) < 6000:
    cam, i = cams[rng.integers(len(cams))], int(rng.integers(len(veh)))
    ts = frame_times(veh, i)
    res = evaluate_track(cam, i, veh, ts, plate, Criteria())
    k = int(rng.integers(len(ts)))
    z = veh.z(i, ts[k])
    v = [*cam.pos, *cam.fwd, cam.hfov_deg, veh.x[i], veh.plate_y[i], z, veh.speed[i], 0.52, 0.11, 0.077]
    for j in range(len(veh)):
        zj = veh.z(j, ts[k])
        L, W, H = veh.size[j]
        if j != i and zj < z - 1e-3:
            v += [veh.x[j] - W / 2, 0, zj, veh.x[j] + W / 2, H, zj + L]
    lines.append("G," + ",".join(repr(float(x)) for x in v))
    expect.append((bool(res["ok"][k]), float(res["h_px"][k]), float(res["theta"][k]), float(res["visible"][k])))

dual = layouts["Dual partitioned"]
truth, reads = read_tracks(simulate(dual, veh, plate, Criteria()), seed=3)
fused = {}
for n, pc in enumerate(reads):
    if not any(pc):
        continue
    for c, frames in enumerate(pc):
        for chars, conf, w in frames:
            lines.append(f"R,{n},{c}," + "".join(A[x] for x in chars) + f",{w!r},"
                         + ",".join(repr(float(p)) for p in conf))
    out = []
    for rule in RULES.values():
        key, score = rule(pc)
        out.append(("-" if key is None else "".join(A[x] for x in key), score))
    fused[str(n)] = out

with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
    f.write("\n".join(lines))
got = subprocess.run(["dotnet", "run", "--project", str(ROOT / "csharp_check/Core"), "-c", "Release", "--", f.name],
                     capture_output=True, text=True, check=True).stdout.split("\n")
g = [l.split(",") for l in got if l.startswith("G,")]
assert len(g) == len(expect)
mism = sum(bool(int(a[1])) != e[0] for a, e in zip(g, expect))
maxh = max(abs(float(a[2]) - e[1]) for a, e in zip(g, expect))
maxt = max(abs(float(a[3]) - e[2]) for a, e in zip(g, expect))
maxv = max(abs(float(a[4]) - e[3]) for a, e in zip(g, expect))
partial = sum(0 < e[3] < 1 for e in expect)
print(f"geometry: {len(expect)} cases, {sum(e[0] for e in expect)} readable, {mism} flag mismatches, "
      f"max |dh|={maxh:.2e} px, max |dtheta|={maxt:.2e} deg, "
      f"max |dvisible|={maxv:.2e} ({partial} partly hidden plates)")
bad, total = 0, 0
for l in got:
    if l.startswith("F,"):
        _, n, *vals = l.split(",")
        for val, (text, score) in zip(vals, fused[n]):
            t, s = val.split(":")
            total += 1
            bad += not (t == text and abs(float(s) - score) < 1e-6)
print(f"fusion: {len(fused)} passages, {total} decisions, {bad} mismatches")
sys.exit(1 if mism or bad or maxv > 1e-9 else 0)
