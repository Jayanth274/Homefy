"""Brow diagnosis from cached predictions. For each way of measuring brow height: how well does
MediaPipe follow the annotated brow movement (correlation after removing each video's own
baseline), and how well do the tool's brow events agree with events found in the annotations.
The way of measuring is chosen on the dev videos and reported on the test videos."""
import json
import sys

import numpy as np
import pandas as pd

import eval_baseline as eb
from eval_baseline import HERE, SPLIT
from face_lock import FaceLock
from events import baseline, runs

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 900
RIGHT, LEFT = (range(17, 22), (36, 39)), (range(22, 27), (45, 42))   # brow points, eye corners


def load(vid):
    """Face-lock predictions; made now for any video that eval_lock.py has not covered (the dev videos)."""
    eb.FaceEngine = FaceLock
    folder = next((HERE / "data" / "300VW").rglob(vid + "/vid.avi")).parent
    cache = HERE / "data" / "preds" / "facelock"
    cache.mkdir(parents=True, exist_ok=True)
    return eb.predict_video(folder, FRAMES, cache / f"{vid}_{FRAMES}.npz")


def gap(p, brow, corners, use, vertical=False):
    pts = [i for i in brow][use]
    b = p[:, pts].mean(1)
    mid = (p[:, corners[0]] + p[:, corners[1]]) / 2
    iod = np.linalg.norm(p[:, 36] - p[:, 45], axis=1)
    if vertical:
        axis = (p[:, 45] - p[:, 36]) / iod[:, None]
        return ((mid - b) * np.stack([-axis[:, 1], axis[:, 0]], 1)).sum(1) / iod
    return np.linalg.norm(b - mid, axis=1) / iod


VARIANTS = {"tool: one point": (slice(2, 3), False), "mean of 3 middle points": (slice(1, 4), False),
            "mean of 5 points": (slice(0, 5), False), "mean of 3 inner points": (slice(2, 5), False),
            "mean of 3 middle, vertical": (slice(1, 4), True)}

def noise_sd(v):
    """Measurement noise from frame-to-frame differences, so real slow movement does not inflate it."""
    d = np.diff(v)
    d = d[~np.isnan(d)]
    return 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2)


def active(v, fps, rel_up, rel_down, noise=False):
    """Frames inside a raise run and inside a lowering run, same rules as events.py."""
    b, s = baseline(pd.DataFrame({"v": v}), "v")
    if noise:
        s = noise_sd(v)
    t = np.arange(len(v)) * 1000 / fps
    out = []
    for cond in (v > max(b * rel_up, b + 3 * s), v < min(b * rel_down, b - 3 * s)):
        on = np.zeros(len(v), bool)
        for a, z in runs(cond & ~np.isnan(v), t, 1000 / fps, 200):
            on[a:z + 1] = True
        out.append(on)
    return out


def evaluate(videos, variant, rel_up=1.15, rel_down=0.88, noise=False):
    use, vertical = VARIANTS[variant]
    corr, c = [], np.zeros((2, 3), int)
    for v in videos:
        both = ~np.isnan(v["gt"]).any((1, 2)) & ~np.isnan(v["pred"]).any((1, 2))
        for brow, corners in (RIGHT, LEFT):
            g, p = (gap(v[k][both], brow, corners, use, vertical) for k in ("gt", "pred"))
            if len(g) < 60:
                continue
            corr.append(np.corrcoef(g - np.median(g), p - np.median(p))[0, 1])
            for k, (ga, pa) in enumerate(zip(active(g, float(v["fps"]), rel_up, rel_down, noise),
                                             active(p, float(v["fps"]), rel_up, rel_down, noise))):
                c[k] += [ga.sum(), pa.sum(), (ga & pa).sum()]
    f = lambda a, b: a / b if b else np.nan
    r = {"corr": float(np.nanmedian(corr))}
    for k, name in enumerate(("raise", "lower")):
        r[name + "_rec"], r[name + "_prec"] = f(c[k, 2], c[k, 0]), f(c[k, 2], c[k, 1])
        r[name + "_f1"] = f(2 * c[k, 2], c[k, 0] + c[k, 1])
    r["f1"] = np.nanmean([r["raise_f1"], r["lower_f1"]])
    return r


def show(name, r):
    print(f"{name:30s}{r['corr']:7.3f}{r['raise_rec']:8.3f}{r['raise_prec']:7.3f}"
          f"{r['lower_rec']:8.3f}{r['lower_prec']:7.3f}{r['f1']:7.3f}")


def main():
    split = json.loads(SPLIT.read_text())
    dev, test = [load(v) for v in split["dev"]], [load(v) for v in split["test"]]
    head = f"{'':30s}{'corr':>7s}{'rais R':>8s}{'P':>7s}{'low R':>8s}{'P':>7s}{'F1':>7s}"
    print("DEV\n" + head)
    res = {n: evaluate(dev, n) for n in VARIANTS}
    for n, r in res.items():
        show(n, r)
    best = max(res, key=lambda n: res[n]["f1"] if not np.isnan(res[n]["f1"]) else -1)
    print(f"\nchosen on dev: {best}")

    print("\nthreshold sweep on dev for the chosen measure (raise factor, lowering factor)")
    grid = {(u, d): evaluate(dev, best, u, d) for u in (1.05, 1.10, 1.15, 1.25) for d in (0.95, 0.92, 0.88, 0.82)}
    for (u, d), r in sorted(grid.items(), key=lambda kv: -kv[1]["f1"])[:4]:
        print(f"  {u:.2f} / {d:.2f}   F1 {r['f1']:.3f}")
    (u, d) = max(grid, key=lambda k: grid[k]["f1"] if not np.isnan(grid[k]["f1"]) else -1)

    print("\nTEST\n" + head)
    show("tool today (1.15 / 0.88)", evaluate(test, "tool: one point"))
    show(f"{best}, same factors", evaluate(test, best))
    show(f"{best}, {u:.2f} / {d:.2f}", evaluate(test, best, u, d))
    show(f"{best}, noise-based guard", evaluate(test, best, noise=True))
    show(f"{best}, noise guard {u:.2f} / {d:.2f}", evaluate(test, best, u, d, noise=True))

if __name__ == "__main__":
    main()