"""Camera layouts. z = 0 is the camera line."""
from .geometry import auto_frame, min_readable_distance


def gantry(road, zone=(8, 12), height=6.0, res=(1920, 1080)):
    return [auto_frame((road.lane_centre(l), height, 0.0), [l], zone, road, res=res, name=f"gantry-L{l+1}")
            for l in range(road.n_lanes)]


def side(road, which, zone=(8, 12), lanes=None, height=6.0, res=(1920, 1080), offset=None):
    lanes = list(range(road.n_lanes)) if lanes is None else list(lanes)
    edge = road.n_lanes * road.lane_width / 2
    x = edge + (road.shoulder_offset if offset is None else offset)
    x = x if which == "right" else -x
    return auto_frame((x, height, 0.0), lanes, zone, road, res=res,
                      name=f"{which}-z{zone[0]}-{zone[1]}-L{''.join(str(l+1) for l in lanes)}-h{height:g}")


def original_layouts(road):
    """The four layouts with the fixed 8-12 m design zone of the first prototype."""
    r, l = side(road, "right"), side(road, "left")
    return {"Gantry": gantry(road), "Right-side": [r], "Left-side": [l], "Dual-side": [l, r]}


def matched_layouts(road, theta_max=35.0, height=6.0, plate_y=0.5, depth=8.0, res=(1920, 1080)):
    """Design zones that start where the incidence limit can actually be met."""
    edge = road.n_lanes * road.lane_width / 2 + road.shoulder_offset
    def start(x_cam, lanes):
        lat = max(abs(x_cam - road.lane_centre(l)) for l in lanes)
        return max(8.0, float(round(min_readable_distance(lat, height - plate_y, theta_max) + 0.5, 1)))
    every = list(range(road.n_lanes))
    z = start(edge, every)
    r = side(road, "right", (z, z + depth), height=height, res=res)
    l = side(road, "left", (z, z + depth), height=height, res=res)
    # lane-partitioned pair: each pole frames only its nearest lanes (two for a 3-lane road)
    half = (road.n_lanes + 1) // 2 + (road.n_lanes % 2 == 0)
    half = min(max(half, 1), road.n_lanes)
    rl, ll = every[-half:], every[:half]
    z2 = start(edge, rl)
    return {"Gantry": gantry(road, height=height, res=res), "Right-side": [r], "Left-side": [l],
            "Dual-side": [l, r],
            "Dual partitioned": [side(road, "left", (z2, z2 + depth), ll, height, res),
                                 side(road, "right", (z2, z2 + depth), rl, height, res)]}
