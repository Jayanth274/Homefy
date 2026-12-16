"""Why does the tool report closures that the annotations do not show? Uses the cached predictions."""
import json

import numpy as np

import eval_eyelid as E
from eval_baseline import SPLIT
from events import runs

REL = 0.5


def episodes(v, valid, fps, min_ms):
    ref = np.nanpercentile(v[valid], 75)
    on = valid & (v < REL * ref)
    t = np.arange(len(v)) * 1000 / fps
    return ref, runs(on, t, 1000 / fps, min_ms)


def main():
    split = json.loads(SPLIT.read_text())
    vids = [E.load(v) for v in split["dev"] + split["test"]]
    rows = []                                   # one row per reported closure
    for v in vids:
        valid = ~np.isnan(v["gt"]).any((1, 2)) & ~np.isnan(v["pred"]).any((1, 2))
        if valid.sum() < 60:
            continue
        fps = float(v["fps"])
        for eye in E.EYES:
            gv = np.where(valid, E.gt_opening(v["gt"], eye), np.nan)
            pv = np.where(valid, E.opening(v["pred"], eye, E.VARIANTS[0]), np.nan)
            gref, g_runs = episodes(gv, valid, fps, 50)
            pref, p_runs = episodes(pv, valid, fps, 50)
            for a, b in p_runs:
                match = any(a <= y and x <= b for x, y in g_runs)
                rows.append((match, (b - a + 1) * 1000 / fps, np.nanmin(pv[a:b + 1]) / pref,
                             np.nanmin(gv[max(a - 2, 0):b + 3]) / gref))
    r = np.array(rows, float)
    m, u = r[r[:, 0] == 1], r[r[:, 0] == 0]
    print(f"reported closures: {len(r)}  matched {len(m)}  unmatched {len(u)}\n")
    print(f"{'':12s}{'median ms':>11s}{'depth':>8s}{'annot depth':>13s}")
    for name, x in (("matched", m), ("unmatched", u)):
        print(f"{name:12s}{np.median(x[:, 1]):11.0f}{np.median(x[:, 2]):8.2f}{np.median(x[:, 3]):13.2f}")
    print("(depth = lowest opening as a share of the typical open level; 'annot depth' is the same from the annotations)")
    print(f"\nunmatched closures where the annotations also dip below 0.7: {np.mean(u[:, 3] < 0.7):.2f}")
    print(f"unmatched closures shorter than 100 ms: {np.mean(u[:, 1] < 100):.2f}   (matched: {np.mean(m[:, 1] < 100):.2f})")
    print("\nminimum duration sweep (all 40 videos)\nmin ms   kept   share matched")
    for ms in (50, 100, 150, 200):
        k = r[r[:, 1] >= ms]
        print(f"{ms:6d}{len(k):7d}{np.mean(k[:, 0]):10.3f}")


if __name__ == "__main__":
    main()