#!/usr/bin/env python3
"""Per-lane success rates with Wilson intervals from the Unity log (passages.csv).
A passage counts as read if ANY listed camera read it (decision-level OR)."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from lprs_twin.stats import wilson


def main(path):
    d = pd.read_csv(path)
    for label, g in list(d.groupby("camera")) + [("ANY camera", d)]:
        p = g.groupby(["trial", "vehicle", "lane"])["read"].max().reset_index()
        print(f"\n{label}")
        for lane, q in p.groupby("lane"):
            k, n = int(q["read"].sum()), len(q)
            lo, hi = wilson(k, n)
            print(f"  lane {lane}: {100*k/n:5.1f} %  [{lo:.1f}, {hi:.1f}]  n={n}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "passages.csv")
