"""Greedy camera selection. Coverage |union of passages read| is monotone submodular, so the greedy
set of K cameras reaches at least (1 - 1/e) of the best K-subset of the candidate pool."""
import itertools
import numpy as np
from .layouts import side
from .readability import simulate, read_flags


def candidate_pool(road, res=(1920, 1080)):
    lanesets = [[0, 1, 2], [0, 1], [1, 2], [0], [1], [2]]
    zones = [(9, 14), (12, 18), (16, 24), (20, 28)]
    return [side(road, w, z, ls, h, res) for w, z, ls, h in
            itertools.product(("left", "right"), zones, lanesets, (6.0, 8.0))]


def coverage_matrix(cams, scenes, plate, crit):
    cols = [np.concatenate([read_flags(simulate([c], v, plate, crit))[:, 0] for v in scenes]) for c in cams]
    return np.array(cols).T


def greedy(cover, lane, k_max):
    """Greedily add the camera that reads the most still-unread passages; stop when none adds any."""
    chosen, covered = [], np.zeros(len(lane), bool)
    for _ in range(k_max):
        gain = (cover & ~covered[:, None]).sum(0)
        best = int(np.argmax(gain))
        if gain[best] == 0:
            break
        chosen.append(best)
        covered |= cover[:, best]
    return chosen
