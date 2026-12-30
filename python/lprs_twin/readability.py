"""Frame-level readability predicate with ray-cast occlusion."""
from dataclasses import dataclass
import numpy as np
from .geometry import PLATE_NORMAL


@dataclass(frozen=True)
class Criteria:
    h_min_px: float = 15.0        # R1 projected character height
    theta_max_deg: float = 35.0   # R2 incidence angle
    visible_min: float = 0.95     # R4 unoccluded fraction of plate samples
    blur_max_ratio: float = 0.12    # R5 motion blur during exposure / character height
    angle_mode: str = "los"       # "los" (line of sight) or "axis" (optical axis, first prototype)


def plate_samples(plate, nx=7, ny=3):
    xs = np.linspace(-0.5, 0.5, nx) * plate["width"]
    ys = np.linspace(-0.5, 0.5, ny) * plate["height"]
    return np.array([[x, y, 0.0] for y in ys for x in xs])


def segments_hit_boxes(origin, targets, lo, hi):
    """Slab test. targets (F,S,3); lo, hi (F,B,3). Returns (F,S) True if any box blocks the segment."""
    d = targets - origin                                  # (F,S,3)
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)[:, :, None, :]
    t1 = (lo[:, None, :, :] - origin) / d
    t2 = (hi[:, None, :, :] - origin) / d
    tn = np.minimum(t1, t2).max(-1)
    tf = np.maximum(t1, t2).min(-1)
    return ((tf >= np.maximum(tn, 0.0)) & (tn < 1.0 - 1e-4)).any(-1)


def evaluate_track(cam, i, veh, t, plate, crit, zone=None):
    """Evaluate vehicle i at frame times t. Returns dict of per-frame arrays."""
    F = len(t)
    z = veh.z(i, t)
    centre = np.stack([np.full(F, veh.x[i]), np.full(F, veh.plate_y[i]), z], -1)
    pos = np.asarray(cam.pos, float)
    r, u, f = cam.basis()

    normal, turn = PLATE_NORMAL, None
    if veh.plate_yaw_deg is not None:
        a, b = np.radians(veh.plate_yaw_deg[i]), np.radians(veh.plate_tilt_deg[i])
        Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
        turn = Ry @ Rx
        normal = turn @ PLATE_NORMAL
    los = pos - centre
    rng = np.linalg.norm(los, axis=-1)
    cos_los = (los @ normal) / rng
    theta_los = np.degrees(np.arccos(np.clip(cos_los, -1, 1)))
    theta_axis = np.degrees(np.arccos(np.clip(-f @ PLATE_NORMAL, -1, 1)))
    theta = theta_los if crit.angle_mode == "los" else np.full(F, theta_axis)

    local = plate_samples(plate) if turn is None else plate_samples(plate) @ turn.T
    samples = centre[:, None, :] + local[None]
    px, depth = cam.project(samples)
    in_frame = ((depth > 0) & (px[..., 0] >= 0) & (px[..., 0] < cam.res[0])
                & (px[..., 1] >= 0) & (px[..., 1] < cam.res[1])).all(-1)

    ch = plate["char_height"] / 2.0
    half = np.array([0, ch, 0]) if turn is None else turn @ np.array([0, ch, 0])
    top, _ = cam.project(centre + half)
    bot, _ = cam.project(centre - half)
    h_px = np.linalg.norm(top - bot, axis=-1)

    c0, _ = cam.project(centre)
    c1, _ = cam.project(centre - np.array([0, 0, veh.speed[i] * cam.exposure_s]))
    blur = np.linalg.norm(c1 - c0, axis=-1)

    with np.errstate(invalid="ignore"):
        geom = (in_frame & (h_px >= crit.h_min_px) & (theta <= crit.theta_max_deg)
                & (theta_los < 90) & (blur <= crit.blur_max_ratio * h_px))
    if zone is not None:
        geom &= (z >= zone[0]) & (z <= zone[1])

    # Visibility is computed for every frame in which the plate is in view, not only for frames that
    # already pass R1, R2 and R5: the reader is attempted on marginal frames as well.
    attempt = in_frame & (theta_los < 90)
    visible, mask = np.zeros(F), np.zeros((F, samples.shape[1]), bool)
    idx = np.flatnonzero(attempt)
    if len(idx):
        others = np.flatnonzero(np.arange(len(veh)) != i)
        zo = veh.z0[others] - veh.speed[others] * (t[idx, None] - veh.t_enter[others])   # (f,B)
        lng, wid, hgt = veh.size[others].T
        # keep only boxes that can lie between camera and target
        near = ((zo < z[idx, None] - 1e-3) & (zo + lng > min(pos[2], 0) - 1.0)).any(0)
        if near.any():
            o, zo = others[near], zo[:, near]
            lng, wid, hgt = veh.size[o].T
            n = len(idx)
            lo = np.stack([np.broadcast_to(veh.x[o] - wid / 2, (n, len(o))), np.zeros((n, len(o))), zo], -1)
            hi = np.stack([np.broadcast_to(veh.x[o] + wid / 2, (n, len(o))),
                           np.broadcast_to(hgt, (n, len(o))), zo + lng], -1)
            mask[idx] = segments_hit_boxes(pos, samples[idx], lo, hi)
        visible[idx] = 1.0 - mask[idx].mean(-1)
    ok = geom & (visible >= crit.visible_min)
    return {"ok": ok, "h_px": np.nan_to_num(h_px), "theta": theta_los, "blur": np.nan_to_num(blur / np.maximum(h_px, 1e-9)),
            "visible": visible, "geom": geom, "z": z, "hidden": mask}


def frame_times(veh, i, fps=30.0, z_far=45.0, z_near=3.0):
    t0 = veh.t_enter[i] + max(veh.z0[i] - z_far, 0.0) / veh.speed[i]
    t1 = veh.t_enter[i] + max(veh.z0[i] - z_near, 0.0) / veh.speed[i]
    k0, k1 = int(np.ceil(t0 * fps)), int(np.floor(t1 * fps))
    return np.arange(k0, k1 + 1) / fps


def simulate(cameras, veh, plate, crit, fps=30.0, zone=None):
    """tracks[i][c] = per-frame dict for vehicle i and camera c."""
    out = []
    for i in range(len(veh)):
        t = frame_times(veh, i, fps)
        out.append([evaluate_track(c, i, veh, t, plate, crit, zone) for c in cameras])
    return out


def read_flags(tracks, min_frames=3):
    """(n_vehicles, n_cameras) True if the camera has at least min_frames readable frames."""
    return np.array([[tr["ok"].sum() >= min_frames for tr in row] for row in tracks])
