"""Regenerate the paper figures from results/*.csv:  python analysis/make_figures.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, F = ROOT / "results", ROOT / "figures"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e4e0",
                     "lines.linewidth": 2, "legend.frameon": False, "savefig.dpi": 400})


def save(fig, name):
    fig.savefig(F / name, bbox_inches="tight")
    fig.savefig(F / name.replace(".png", ".pdf"), bbox_inches="tight")      # vector copy for the publisher
    plt.close(fig)


def framework():
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
    top = ["Inputs\nroad, plate format,\ntraffic, cameras", "Feasibility\nangle, range,\nwindow, gap",
           "Scene and traffic\nseeded, paired\nvehicle streams", "Virtual sensing\nprojection and\nray-cast occlusion"]
    bot = ["Design decision\ncoverage, false reads,\nintervals", "Layout search\nzone start, greedy\nselection, errors",
           "Fusion\nOR, AND, voting,\nDS, CEF", "Reading\npredicate R1-R5,\nsurrogate, two\nrecognisers"]
    for y, row in ((26, top), (4, bot)):
        for i, text in enumerate(row):
            ax.add_patch(FancyBboxPatch((1 + i * 25, y), 21, 14, boxstyle="round,pad=0.5", fc="#f7f7f4", ec="#333333"))
            head, rest = text.split("\n", 1)
            ax.text(11.5 + i * 25, y + 11, head, ha="center", va="center", weight="bold", fontsize=8.5)
            ax.text(11.5 + i * 25, y + 5, rest, ha="center", va="center", fontsize=7.2)
    arrow = dict(arrowstyle="->", lw=1.4, color="#333333")
    for i in range(3):
        ax.annotate("", (25.3 + i * 25, 33), (22.7 + i * 25, 33), arrowprops=arrow)
        ax.annotate("", (22.7 + i * 25, 11), (25.3 + i * 25, 11), arrowprops=arrow)
    ax.annotate("", (86.5, 18.8), (86.5, 25.2), arrowprops=arrow)
    save(fig, "fig1_framework.png")


def scenes():
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 5.1))
    for ax, i, t in zip(axes.flat, (2, 3, 4, 5), ("(a) Gantry", "(b) One pole, left of the view", "(c) One pole, right of the view", "(d) Two poles")):
        ax.imshow(plt.imread(F / f"image{i}.png")); ax.axis("off"); ax.set_title(t, fontsize=9)
    fig.tight_layout()
    save(fig, "fig2_scenes.png")


def angle():
    z = np.linspace(5, 30, 300)
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    ax.axvspan(8, 12, color="#e9e9e4", zorder=0)
    ax.text(10, 63, "prototype\nread zone", ha="center", va="top", fontsize=8)
    for (name, x), c, ls in zip((("own lane (gantry)", 0.0), ("near lane, 2.75 m", 2.75),
                                 ("middle lane, 6.25 m", 6.25), ("far lane, 9.75 m", 9.75)), C, ("-", "--", "-.", ":")):
        ax.plot(z, np.degrees(np.arccos(z / np.sqrt(x * x + 5.5 ** 2 + z * z))), color=c, ls=ls, label=name)
    ax.axhline(35, color="#333333", lw=1)
    ax.text(29.8, 36, "35° limit", ha="right", fontsize=8)
    ax.set_xlabel("Longitudinal distance from camera line z (m)"); ax.set_ylabel("Incidence angle θ (deg)")
    ax.set_ylim(0, 65); ax.legend(fontsize=8, loc="upper right")
    save(fig, "fig3_incidence.png")


def gap():
    d = pd.read_csv(R / "e10_gap.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for name, c, ls, mk in zip(("Gantry", "Dual-side", "Dual partitioned", "Single long-range"), C,
                               ("-", "--", "-.", ":"), ("o", "s", "^", "D")):
        s = d[d.layout == name]
        ax.plot(s.gap_m, s["all"], color=c, ls=ls, marker=mk, ms=6, label={"Single long-range": "single pole, 20-28 m zone"}.get(name, name))
    ax.set_xlabel("Bumper-to-bumper gap (m)"); ax.set_ylabel("Geometric coverage (%)"); ax.set_ylim(0, 105)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig4_gap.png")


def resolution():
    d = pd.read_csv(R / "e5_resolution_charheight.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
    for ax, res in zip(axes, ("Full HD", "4K")):
        for name, lane, c, ls, mk, lab in (("Left-side", "lane3", C[0], "-", "o", "single pole (16.5 m zone), far lane"),
                                           ("Dual partitioned", "all", C[1], "--", "s", "partitioned pair, all lanes")):
            s = d[(d.resolution == res) & (d.layout == name)]
            ax.plot(s.h_min_px, s[lane], color=c, ls=ls, marker=mk, ms=6, label=lab)
        ax.set_title(res, fontsize=9); ax.set_xlabel("Required character height (px)"); ax.set_ylim(-3, 105)
    axes[0].set_ylabel("Geometric coverage (%)"); axes[0].legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 0.1))
    save(fig, "fig5_resolution.png")


def fusion():
    d = pd.read_csv(R / "e8_fusion.csv")
    d = d[d.layout == "Dual partitioned"]
    rules = ["OR (best frame)", "Majority", "Confidence-weighted", "Dempster-Shafer", "AND (agreement)", "CEF (proposed)"]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    y = np.arange(len(rules))
    for k, (var, c, lab) in enumerate(zip(("nominal", "correlated errors x3", "over-confident"), C,
                                          ("nominal reader", "correlated errors ×3", "over-confident reader"))):
        s = d[d.reader == var].set_index("rule").loc[rules]
        ax.barh(y + (k - 1) * 0.27, s.correct, height=0.23, color=c, label=lab,
                xerr=[s.correct - s.correct_lo, s.correct_hi - s.correct], error_kw=dict(lw=0.8))
    ax.set_yticks(y, [r.replace(" (proposed)", " (this work)") for r in rules]); ax.invert_yaxis()
    ax.set_xlabel("Correct reads (%) at a validation false-read target of 0.5 %")
    ax.grid(axis="y", visible=False); ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3)
    save(fig, "fig6_fusion.png")


def crops():
    """Rectified recogniser inputs: one plate per column, four viewing conditions."""
    import json, sys
    sys.path.insert(0, str(ROOT / "python"))
    from lprs_twin.geometry import Road
    from lprs_twin.layouts import matched_layouts
    from lprs_twin.rendering import Renderer, sample_look, plate_corners
    plate = json.loads((ROOT / "configs/plates.json").read_text())["EU"]
    lay, R, rng = matched_layouts(Road()), Renderer(plate), np.random.default_rng(4)
    left, gantry, pair = lay["Left-side"][0], lay["Gantry"][1], lay["Dual partitioned"][0]
    cases = [("Gantry, 10 m", gantry, 0.0, 10.0, None), ("Partitioned, 16 m", pair, 0.0, 16.0, None),
             ("Single pole, far lane, 17 m", left, 3.5, 17.0, None), ("Single pole, far lane, 30 m", left, 3.5, 30.0, None),
             ("Partitioned, partly hidden", pair, 0.0, 16.0, [0, 1, 2, 3])]
    fig, axes = plt.subplots(3, 5, figsize=(7.0, 1.75))
    for j, (name, cam, x, z, hid) in enumerate(cases):
        h = np.zeros(21, bool)
        if hid: h[hid] = True
        q = plate_corners(cam, x, .5, z, plate)
        a, b = cam.project(np.array([[x, .5, z], [x, .5, z - 60 / 3.6 / 2000]]))[0]
        px = np.linalg.norm(q[3] - q[0]) * plate["char_height"] / plate["height"]
        for i in range(3):
            ax = axes[i, j]
            ax.imshow(R.crop(R.texture(sample_look(rng)), q, b - a, rng, h, rng.uniform(.5, .9), rng.uniform(.8, 1.15)), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
        axes[0, j].set_title(f"{name}\n({px:.0f} px characters)", fontsize=6.8)
    fig.subplots_adjust(wspace=.06, hspace=.08, left=0, right=1, bottom=0, top=.82)
    save(fig, "fig7_crops.png")


def rendered():
    a, f = pd.read_csv(R / "e12_reader_accuracy.csv"), pd.read_csv(R / "e13_rendered_fusion.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw=dict(width_ratios=[1, 1.25]))
    s = a[a.factor == "char_height_px"]
    mid = np.sqrt(s.low * s.high)
    ax.plot(mid, s.char_accuracy, color=C[0], marker="o", ms=5, label="character")
    ax.plot(mid, s.plate_accuracy, color=C[1], ls="--", marker="s", ms=5, label="whole plate")
    ax.axvline(15, color="#333333", lw=1); ax.text(15.8, 82, "R1 limit,\n15 px", fontsize=8)
    ax.set_xscale("log"); ax.set_xticks([6, 8, 10, 15, 20, 30, 40], ["6", "8", "10", "15", "20", "30", "40"]); ax.minorticks_off()
    ax.set_xlabel("Character height (px)"); ax.set_ylabel("Correct (%)"); ax.set_ylim(45, 102)
    ax.set_title("(a) Trained recogniser, single crops", fontsize=9); ax.legend(fontsize=8, loc="lower right")
    rules = ["OR (best frame)", "Majority", "Confidence-weighted", "Dempster-Shafer", "AND (agreement)", "CEF (proposed)"]
    y = np.arange(len(rules))
    for k, (lay, c, lab) in enumerate((("Dual partitioned", C[0], "partitioned pair"), ("Dual-side", C[1], "non-partitioned pair"))):
        t = f[f.layout == lay].set_index("rule").loc[rules]
        bx.barh(y + (k - .5) * .36, t.correct, height=.32, color=c, label=lab, xerr=[t.correct - t.correct_lo, t.correct_hi - t.correct], error_kw=dict(lw=.8))
    bx.set_yticks(y, [r.replace(" (proposed)", " (this work)") for r in rules], fontsize=8); bx.invert_yaxis(); bx.set_xlim(0, 100)
    bx.set_xlabel("Correct reads (%)"); bx.grid(axis="y", visible=False)
    bx.set_title("(b) Fusion of rendered reads", fontsize=9); bx.legend(fontsize=7.5, loc="lower center", bbox_to_anchor=(.4, -.42), ncol=2)
    fig.tight_layout()
    save(fig, "fig8_rendered.png")


def coordinates():
    """Road frame, camera poses of the partitioned pair and of a single pole, and sign conventions."""
    d = pd.read_csv(R / "e23_layout_poses.csv")
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.8, 5.3), gridspec_kw=dict(height_ratios=[1.75, 1]))
    for a in (ax, bx): a.grid(False)
    ax.add_patch(plt.Rectangle((0, -5.25), 30, 10.5, fc="#ececea", ec="none", zorder=0))
    for y in (-1.75, 1.75): ax.plot([0, 30], [y, y], color="white", lw=1.6, ls=(0, (6, 4)), zorder=1)
    for y in (-5.25, 5.25): ax.plot([0, 30], [y, y], color="#777777", lw=1.2)
    for k, x in enumerate((-3.5, 0, 3.5)): ax.text(30.4, x, f"lane {k + 1}\nx = " + ("0" if x == 0 else f"{x:+.1f}") + " m", ha="left", va="center", fontsize=7.5)
    t = d[d.layout == "Dual partitioned"].reset_index(drop=True)
    for i, r in t.iterrows():
        z = np.array([0, 24.0]); h = r.hfov_deg / 2
        lo, hi = r.x + z * np.tan(np.radians(r.yaw_deg - h)), r.x + z * np.tan(np.radians(r.yaw_deg + h))
        ax.fill_between(z, lo, hi, color=C[i], alpha=.16, lw=0)
        ax.plot([0, 12], [r.x, r.x + 12 * np.tan(np.radians(r.yaw_deg))], color=C[i], ls="-.", lw=1.1)
        ax.plot(0, r.x, marker="s", ms=8, color=C[i])
        ax.text(-.5, r.x, ("left pole" if r.x < 0 else "right pole") + f"\nx = {r.x:+.2f} m\nyaw {r.yaw_deg:+.1f}°", ha="right", va="center", fontsize=7.5)
    for k, x in enumerate((-3.5, 0, 3.5)): ax.plot(0, x, marker="^", ms=6, color="#333333")
    ax.text(-.5, 0, "gantry\ncameras", ha="right", va="center", fontsize=7.5)
    ax.axvspan(12.4, 20.4, color="#333333", alpha=.08); ax.text(16.4, 6.7, "design zone 12.4-20.4 m", ha="center", fontsize=7.5)
    ax.add_patch(plt.Rectangle((22, -.9), 4.5, 1.8, fc="#9fb7d4", ec="#333333", lw=.8, zorder=3))
    ax.annotate("", (19.8, 0), (22, 0), arrowprops=dict(arrowstyle="->", lw=1.3)); ax.text(19.0, .5, "plate normal and\ntravel (-z)", fontsize=6.8, ha="center", va="bottom", zorder=5)
    ax.annotate("", (3.4, -7.4), (0, -7.4), arrowprops=dict(arrowstyle="->", lw=1.3)); ax.text(3.6, -7.4, "+z (upstream)", va="center", fontsize=7.5)
    ax.annotate("", (0, -4.7 + .2), (0, -7.4), arrowprops=dict(arrowstyle="->", lw=1.3)) if False else None
    ax.annotate("", (9.5, -5.6), (9.5, -8.0), arrowprops=dict(arrowstyle="->", lw=1.3)); ax.text(9.8, -6.8, "+x (right-hand side of an\napproaching driver)", va="center", fontsize=7.5)
    ax.set_xlim(-4.6, 34); ax.set_ylim(-8.2, 7.6); ax.set_aspect("equal"); ax.axis("off"); ax.set_title("(a) Plan view", fontsize=9, loc="left")
    s_ = d[d.layout == "Gantry"].iloc[0]; q = t.iloc[0]
    bx.plot([0, 30], [0, 0], color="#777777", lw=1.2)
    bx.plot([0, 0], [0, 6], color="#333333", lw=2); bx.plot(0, 6, marker="s", ms=8, color=C[0]); bx.text(-.5, 6, "camera\nH = 6 m", ha="right", va="center", fontsize=7.5)
    zf, L = 14.0, 4.5
    bx.add_patch(plt.Rectangle((zf, 0), L, 1.5, fc="#9fb7d4", ec="#333333", lw=.8)); bx.add_patch(plt.Rectangle((zf - 3.0 - L, 0), L, 1.5, fc="#d9d9d4", ec="#333333", lw=.8))
    bx.plot([0, zf], [6, .5], color=C[1], lw=1.2); bx.plot(zf, .5, marker="o", ms=5, color=C[1]); bx.text(6.2, 4.1, "line of sight", color=C[1], fontsize=7.5)
    bx.annotate("", (zf, 2.1), (zf - 3.0, 2.1), arrowprops=dict(arrowstyle="<->", lw=1)); bx.text(zf - 1.5, 2.35, "gap g", ha="center", fontsize=7.5)
    bx.text(zf - 3 - L / 2, .7, "leader", ha="center", va="center", fontsize=7.5); bx.text(zf + L / 2 + .2, .7, "follower", ha="center", va="center", fontsize=7.5)
    bx.annotate("", (zf, -.75), (0, -.75), arrowprops=dict(arrowstyle="<->", lw=1)); bx.text(zf / 2, -1.5, "d: camera line to the follower's front plate", ha="center", fontsize=7.5)
    bx.annotate("", (27, 3.2), (27, .6), arrowprops=dict(arrowstyle="->", lw=1.3)); bx.text(27.4, 2.4, "+y", fontsize=7.5)
    bx.annotate("", (23.5, .6), (27, .6), arrowprops=dict(arrowstyle="<-", lw=1.3)) if False else None
    bx.text(20, 5.0, f"pitch {q.pitch_deg:+.1f}° (partitioned)\npitch {s_.pitch_deg:+.1f}° (gantry)", fontsize=7.5)
    bx.set_xlim(-4.6, 34); bx.set_ylim(-1.9, 7); bx.set_aspect("equal"); bx.axis("off"); bx.set_title("(b) Side view and definition of d and g", fontsize=9, loc="left")
    fig.tight_layout()
    save(fig, "fig_coordinates.png")


def zone_start():
    d = pd.read_csv(R / "e17_zone_start.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True)
    for ax, f in zip(axes, (1000, 2000)):
        for (n, lab), c, ls, mk in zip((("Gantry", "gantry"), ("Right-side", "single pole"), ("Dual-side", "two poles, all lanes"), ("Dual partitioned", "two poles, partitioned")), C, ("-", "--", "-.", ":"), "osD^"):
            t = d[(d.flow_vph == f) & (d.layout == n)]
            ax.plot(t.zone_start, t["all"], color=c, ls=ls, marker=mk, ms=4, lw=1.5, label=lab)
        ax.axvline(16.5, color="#333333", lw=.8); ax.set_title(f"{f} vehicles per hour per lane", fontsize=9)
        ax.set_xlabel("Start of design zone (m)"); ax.set_ylim(0, 103)
    axes[0].text(16.1, 8, "angle rule,\n16.5 m", fontsize=7.5, ha="right"); axes[0].set_ylabel("Geometric coverage (%)")
    axes[1].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_zone_start.png")


def photos():
    a, f = pd.read_csv(R / "e25_photo_views.csv"), pd.read_csv(R / "e26_photo_fusion.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw=dict(width_ratios=[1, 1.25]))
    for tex, c, ls, mk, lab in (("photo", C[1], "-", "o", "photographs"), ("drawn", C[0], "--", "s", "drawn plates")):
        s = a[(a.factor == "char_height_px") & (a.texture == tex)]
        m = np.sqrt(s.low * s.high)
        ax.errorbar(m, s.plate_accuracy, yerr=[s.plate_accuracy - s.lo, s.hi - s.plate_accuracy], color=c, ls=ls, marker=mk, ms=5, lw=1.6, elinewidth=.8, label=lab)
    ax.axvline(15, color="#333333", lw=1)
    ax.set_xscale("log"); ax.set_xticks([6, 8, 10, 15, 20, 30, 40], ["6", "8", "10", "15", "20", "30", "40"]); ax.minorticks_off(); ax.set_ylim(0, 102)
    ax.text(15.7, 45, "R1 limit,\n15 px", fontsize=7.5); ax.set_xlabel("Character height (px)"); ax.set_ylabel("Whole plate correct (%)")
    ax.set_title("(a) External recogniser, single crops", fontsize=9); ax.legend(fontsize=7.5, loc="lower right")
    rules = ["OR (best frame)", "Majority", "Confidence-weighted", "Dempster-Shafer", "AND (agreement)", "CEF (proposed)"]
    y = np.arange(len(rules)); f = f[f.layout == "Dual partitioned"]
    for k, (t, c, lab) in enumerate((("none", C[0], "no threshold"), ("0.02", C[1], "false reads ≤ 2 %"))):
        g = f[f.target.astype(str) == t].set_index("rule").loc[rules]
        bx.barh(y + (k - .5) * .36, g.correct, height=.32, color=c, label=lab, xerr=[g.correct - g.correct_lo, g.correct_hi - g.correct], error_kw=dict(lw=.8))
    bx.set_yticks(y, [r.replace(" (proposed)", " (this work)") for r in rules], fontsize=8); bx.invert_yaxis(); bx.set_xlim(0, 100)
    bx.set_xlabel("Correct reads (%)"); bx.grid(axis="y", visible=False); bx.set_title("(b) Fusion, partitioned pair", fontsize=9)
    bx.legend(fontsize=7.5, loc="lower center", bbox_to_anchor=(.4, -.42), ncol=2)
    fig.tight_layout()
    save(fig, "fig_photos.png")


if __name__ == "__main__":
    for fn in (framework, scenes, coordinates, angle, crops, gap, resolution, zone_start, fusion, rendered, photos):
        fn()
    print("figures written to", F)
