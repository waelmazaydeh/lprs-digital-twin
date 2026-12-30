"""Road frame (metres): x lateral (+ to the right pole), y up, z distance upstream of the camera line.
Vehicles drive towards -z, so front plates face -z."""
from dataclasses import dataclass
import numpy as np

UP = np.array([0.0, 1.0, 0.0])
PLATE_NORMAL = np.array([0.0, 0.0, -1.0])


@dataclass(frozen=True)
class Road:
    n_lanes: int = 3
    lane_width: float = 3.5
    shoulder_offset: float = 1.0   # pole distance from the road edge

    def lane_centre(self, lane):            # lane 0 is farthest from the right pole
        return (lane - (self.n_lanes - 1) / 2.0) * self.lane_width

    @property
    def pole_x(self):
        return self.n_lanes * self.lane_width / 2.0 + self.shoulder_offset


@dataclass(frozen=True)
class Camera:
    pos: tuple
    fwd: tuple
    hfov_deg: float
    res: tuple = (1920, 1080)
    exposure_s: float = 1.0 / 2000.0
    name: str = "cam"
    roll_deg: float = 0.0          # rotation about the optical axis (installation error studies only)
    k1: float = 0.0                # radial distortion x_d = x_u (1 + k1 r_u^2), normalised coordinates

    @property
    def f_px(self):
        return self.res[0] / (2.0 * np.tan(np.radians(self.hfov_deg) / 2.0))

    def basis(self):
        f = np.asarray(self.fwd, float)
        f = f / np.linalg.norm(f)
        r = np.cross(f, UP)             # image-right
        r = r / np.linalg.norm(r)
        u = np.cross(r, f)
        if self.roll_deg:
            a = np.radians(self.roll_deg)
            r, u = r * np.cos(a) + u * np.sin(a), u * np.cos(a) - r * np.sin(a)
        return r, u, f

    def project(self, pts):
        """World points (...,3) -> pixel (...,2) and depth (...)."""
        r, u, f = self.basis()
        d = np.asarray(pts, float) - np.asarray(self.pos, float)
        depth = d @ f
        safe = np.where(depth > 1e-6, depth, np.nan)
        x, y = (d @ r) / safe, (d @ u) / safe
        if self.k1:
            g = 1.0 + self.k1 * (x * x + y * y)
            x, y = x * g, y * g
        px = self.res[0] / 2.0 + self.f_px * x
        py = self.res[1] / 2.0 - self.f_px * y
        return np.stack([px, py], -1), depth


def auto_frame(pos, lanes, zone, road, plate_y=0.5, res=(1920, 1080), margin=1.08,
               lateral_slack=0.3, name="cam", exposure_s=1.0 / 2000.0):
    """Aim a camera and choose the narrowest horizontal FOV that contains the plate
    positions of the target lanes over the design zone [z1, z2]."""
    pts = np.array([[road.lane_centre(l) + s, plate_y, z]
                    for l in lanes for s in (-lateral_slack, lateral_slack) for z in zone])
    d = pts - np.asarray(pos, float)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    fwd = d.mean(0)
    for _ in range(30):                  # centre the angular bounding box
        cam = Camera(tuple(pos), tuple(fwd), 60.0, res)
        r, u, f = cam.basis()
        tx, ty = (d @ r) / (d @ f), (d @ u) / (d @ f)
        fwd = f + r * (tx.max() + tx.min()) / 2 + u * (ty.max() + ty.min()) / 2
    r, u, f = Camera(tuple(pos), tuple(fwd), 60.0, res).basis()
    tx, ty = np.abs((d @ r) / (d @ f)).max(), np.abs((d @ u) / (d @ f)).max()
    half = max(tx, ty * res[0] / res[1]) * margin
    return Camera(tuple(pos), tuple(fwd / np.linalg.norm(fwd)), float(np.degrees(2 * np.arctan(half))),
                  res, exposure_s, name)


def min_readable_distance(lateral, height_diff, theta_max_deg):
    """Closed form: a plate facing straight upstream satisfies incidence <= theta_max
    only for z >= sqrt(lateral^2 + height_diff^2) / tan(theta_max)."""
    return np.hypot(lateral, height_diff) / np.tan(np.radians(theta_max_deg))


def max_distance_by_resolution(f_px, char_h, h_min_px):
    """Upper bound on slant range (frontal plate) for a character height of h_min_px."""
    return f_px * char_h / h_min_px


def max_readable_distance(f_px, char_h, h_min_px, lateral, height_diff):
    """Closed form for the far end of the readable interval, including range and foreshortening.
    A vertical character seen at range rho and elevation phi spans about f h_c cos(phi) / rho pixels, so with
    D = f h_c / h_min the horizontal range s must satisfy s^2 - D s + dh^2 <= 0. Returns z, or nan if no solution."""
    D = f_px * char_h / h_min_px
    disc = D * D - 4.0 * height_diff ** 2
    if disc < 0:
        return float("nan")
    s = 0.5 * (D + np.sqrt(disc))
    return float(np.sqrt(s * s - lateral ** 2)) if s > abs(lateral) else float("nan")
