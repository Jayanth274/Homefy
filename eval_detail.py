"""Step 1 detail, from cached predictions: filter table, event agreement with the 300VW
annotations under the tool's own thresholds, and the videos where the face is lost most."""
import json
import sys

import numpy as np
import pandas as pd

from eval_baseline import HERE, SPLIT, kalman, one_euro, score, show
from eval_brow import VARIANTS, gap, noise_sd
from events import SPECS, baseline, runs

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 900


def load(vid):
    return dict(np.load(HERE / "data" / "preds" / "mediapipe" / f"{vid}_{FRAMES}.npz"))


def measures(p):
    """Same formulas as engine.measure, on the 68-point layout."""
    d = lambda a, b: np.linalg.norm(a - b, axis=1)
    iod = d(p[:, 36], p[:, 45])
    use = VARIANTS["mean of 3 middle, vertical"][0]
    return pd.DataFrame({
        "mouth_open": d(p[:, 62], p[:, 66]) / iod,
        "mouth_corner_raise": ((p[:, 62, 1] + p[:, 66, 1]) - (p[:, 48, 1] + p[:, 54, 1])) / 2 / iod,
        "brow_gap_r": gap(p, range(17, 22), (36, 39), use, True),
        "brow_gap_l": gap(p, range(22, 27), (45, 42), use, True)})


def active(df, sp, fps, noise=False):
    """Frames inside an event of this kind: same thresholds and minimum duration as the tool."""
    on = np.zeros(len(df), bool)
    bs = baseline(df, sp["col"])
    if bs is None:
        return on
    b, s = bs
    v = df[sp["col"]].to_numpy(float)
    if noise:
        s = noise_sd(v) or s
    m = sp["mode"]
    if m == "above_abs":   cond = v > b + max(3 * s, sp["floor"])
    elif m == "below_abs": cond = v < b - max(3 * s, sp["floor"])
    elif m == "above_rel": cond = v > max(b * sp["rel"], b + 3 * s)
    else:                  cond = v < min(b * sp["rel"], b - 3 * s)
    for a, z in runs(cond, np.arange(len(v)) * 1000 / fps, 1000 / fps, sp["min_ms"]):
        on[a:z + 1] = True
    return on


def main():
    split = json.loads(SPLIT.read_text())

    cands = {"raw": lambda x, f: x}
    for mc in (0.5, 1.0, 2.0, 4.0):
        for b in (0.5, 2.0, 8.0):
            cands[f"one euro mc={mc} b={b}"] = lambda x, f, mc=mc, b=b: one_euro(x, f, mc, b)
    for q in (0.1, 0.5, 2.0, 8.0):
        cands[f"kalman q={q}"] = lambda x, f, q=q: kalman(x, f, q)
    dev = [load(v) for v in split["dev"]]
    print(f"{'DEV VIDEOS':26s}{'found':>7s}{'NME':>8s}{'PCK05':>8s}{'PCK08':>8s}{'PCK10':>8s}"
          f"{'OKS':>7s}{'jitter':>8s}{'blinkR':>8s}{'blinkP':>8s}")
    for name, fn in cands.items():
        show(name, score(dev, fn))

    lost = []
    count = {False: {}, True: {}}
    for vid in split["test"]:
        v = load(vid)
        has_gt = ~np.isnan(v["gt"]).any((1, 2))
        both = has_gt & ~np.isnan(v["pred"]).any((1, 2))
        lost.append((both.sum() / max(has_gt.sum(), 1), vid))
        gt, pred = measures(v["gt"]), measures(v["pred"])
        gt[~both], pred[~both] = np.nan, np.nan
        for noise in (False, True):
            for sp in SPECS:
                if sp["col"] not in gt:
                    continue
                g, p = (active(x, sp, float(v["fps"]), noise) & both for x in (gt, pred))
                c = count[noise].setdefault(sp["type"], np.zeros(3, int))
                c += [g.sum(), p.sum(), (g & p).sum()]

    for noise in (False, True):
        print(f"\nEVENTS, test videos (frames), {'noise-based guard' if noise else 'whole-session spread guard'}")
        print(f"{'event':24s}{'annot':>8s}{'MediaPipe':>11s}{'recall':>8s}{'precision':>11s}")
        for name, (g, p, h) in count[noise].items():
            print(f"{name:24s}{g:8d}{p:11d}{h / g if g else np.nan:8.3f}{h / p if p else np.nan:11.3f}")
    print("\nlowest face-found share:", ", ".join(f"{vid} {share:.2f}" for share, vid in sorted(lost)[:5]))


if __name__ == "__main__":
    main()