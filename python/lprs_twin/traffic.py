"""Traffic generators. The same seed gives the same vehicles for every layout (paired design)."""
from dataclasses import dataclass
import numpy as np

# length, width, height, front-plate height (m)
VEHICLE_CLASSES = {
    "car":   (4.5, 1.80, 1.50, 0.50),
    "van":   (5.5, 2.00, 2.40, 0.65),
    "bus":   (12.0, 2.55, 3.20, 0.70),
    "truck": (16.5, 2.55, 4.00, 0.90),
}


@dataclass
class Vehicles:
    lane: np.ndarray
    x: np.ndarray
    t_enter: np.ndarray
    z0: np.ndarray
    speed: np.ndarray
    size: np.ndarray      # (n,3) length, width, height
    plate_y: np.ndarray
    cls: np.ndarray
    plate_yaw_deg: np.ndarray = None    # rotation of the plate about the vertical axis (error studies only)
    plate_tilt_deg: np.ndarray = None   # rotation about the horizontal axis (error studies only)

    def __len__(self):
        return len(self.lane)

    def z(self, idx, t):
        """Front-face position of vehicle idx at times t."""
        return self.z0[idx] - self.speed[idx] * (np.asarray(t) - self.t_enter[idx])


def _pack(rows, road):
    lane = np.array([r[0] for r in rows])
    names = np.array([r[4] for r in rows])
    size = np.array([VEHICLE_CLASSES[c][:3] for c in names])
    return Vehicles(lane, np.array([road.lane_centre(l) for l in lane]),
                    np.array([r[1] for r in rows]), np.array([r[2] for r in rows]),
                    np.array([r[3] for r in rows]), size,
                    np.array([VEHICLE_CLASSES[c][3] for c in names]), names)


def flow_traffic(road, flow_vph=1000, speed_kmh=60, heavy_share=0.1, per_lane=40,
                 seed=0, min_gap_m=2.0, z_spawn=60.0):
    """Shifted-exponential headways; heavy vehicles split 1:1 between bus and truck, vans fixed at 10 %."""
    rng = np.random.default_rng(seed)
    v = speed_kmh / 3.6
    mean_h = 3600.0 / flow_vph
    probs = [1 - heavy_share - 0.10, 0.10, heavy_share / 2, heavy_share / 2]
    rows = []
    for lane in range(road.n_lanes):
        t, prev_len = rng.uniform(0, mean_h), 0.0
        for _ in range(per_lane):
            cls = rng.choice(list(VEHICLE_CLASSES), p=probs)
            h_min = (prev_len + min_gap_m) / v
            t += h_min + rng.exponential(max(mean_h - h_min, 0.05))
            rows.append((lane, t, z_spawn, v, cls))
            prev_len = VEHICLE_CLASSES[cls][0]
    return _pack(rows, road)


def legacy_traffic(road, t_min=0.58, t_max=0.80, stagger=0.5, per_lane=10, seed=0,
                   speed=8.0, spawn_z=20.0, max_offset_cars=2.0):
    """The generator of the first prototype: uniform spawn intervals, cars only,
    random initial offset per lane and staggered lane starts."""
    rng = np.random.default_rng(seed)
    rows = []
    for lane in range(road.n_lanes):
        t = stagger * lane
        offset = rng.uniform(0, max_offset_cars) * 4.5
        for _ in range(per_lane):
            rows.append((lane, t, spawn_z + offset, speed, "car"))
            t += rng.uniform(t_min, t_max)
    return _pack(rows, road)
