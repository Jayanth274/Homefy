"""Eyelid closure: which way of measuring eye opening agrees best with the annotated closures.
Closures use the tool's own rule (opening below REL x the session's typical open level, 50 ms minimum).
Both sides are scored per closure event, not per frame. Variant chosen on dev, reported on test."""
import json
import sys

import cv2
import numpy as np

from eval_baseline import HERE, SPLIT
from events import runs
from extract_300vw import read_pts
from face_lock import FaceLock

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 900
EYES = {"right": dict(corners=(33, 133), pairs=((160, 144), (159, 145), (158, 153))),
        "left": dict(corners=(362, 263), pairs=((385, 380), (386, 374), (387, 373)))}   # MediaPipe points
GT = {"right": ((37, 41), (38, 40)), "left": ((43, 47), (44, 46))}                    # annotated lid pairs
IDX = sorted({i for e in EYES.values() for c in (e["corners"], *e["pairs"]) for i in c})
COL = {mp: k for k, mp in enumerate(IDX)}
VARIANTS = ["tool: one pair (159/145)", "two outer pairs", "three pairs", "three pairs / eye width"]


def load(vid):
    folder = next((HERE / "data" / "300VW").rglob(vid + "/vid.avi")).parent
    cache = HERE / "data" / "preds" / "eyes"
    cache.mkdir(parents=True, exist_ok=True)
    cache = cache / f"{vid}_{FRAMES}.npz"
    if cache.exists():
        return dict(np.load(cache))
    cap = cv2.VideoCapture(str(folder / "vid.avi"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    eng, pred, gt = FaceLock(), [], []
    for i in range(FRAMES):
        ok, frame = cap.read()
        if not ok:
            break
        _, pts = eng.process(frame, i * 1000.0 / fps)
        ann = folder / "annot" / f"{i + 1:06d}.pts"
        gt.append(read_pts(ann) if ann.exists() else np.full((68, 2), np.nan))
        pred.append(pts[IDX] if pts is not None else np.full((len(IDX), 2), np.nan))
    cap.release()
    eng.close()
    out = {"pred": np.array(pred), "gt": np.array(gt), "fps": np.array(fps)}
    np.savez_compressed(cache, **out)
    return out


def opening(p, eye, variant):
    d = lambda a, b: np.linalg.norm(p[:, COL[a]] - p[:, COL[b]], axis=1)
    pairs, corners = EYES[eye]["pairs"], EYES[eye]["corners"]
    use = {VARIANTS[0]: pairs[1:2], VARIANTS[1]: (pairs[0], pairs[2])}.get(variant, pairs)
    scale = d(*corners) if variant.endswith("width") else d(33, 263)
    return np.mean([d(*q) for q in use], axis=0) / scale


def gt_opening(g, eye):
    iod = np.linalg.norm(g[:, 36] - g[:, 45], axis=1)
    return np.mean([np.linalg.norm(g[:, a] - g[:, b], axis=1) for a, b in GT[eye]], axis=0) / iod


def closures(v, valid, fps, rel):
    on = valid & (v < rel * np.nanpercentile(v[valid], 75))
    return on, runs(on, np.arange(len(v)) * 1000 / fps, 1000 / fps, 50)


def evaluate(videos, variant, rel=0.5):
    c = np.zeros(6)     # annotated events, found events, annotated matched, found matched, frames both closed, ...
    fr = np.zeros(3)    # annotated closed frames, found closed frames, both
    for v in videos:
        valid = ~np.isnan(v["gt"]).any((1, 2)) & ~np.isnan(v["pred"]).any((1, 2))
        if valid.sum() < 60:
            continue
        for eye in EYES:
            fps = float(v["fps"])
            g_on, g_runs = closures(np.where(valid, gt_opening(v["gt"], eye), np.nan), valid, fps, rel)
            p_on, p_runs = closures(np.where(valid, opening(v["pred"], eye, variant), np.nan), valid, fps, rel)
            hit = lambda a, rs: any(a[0] <= b[1] and b[0] <= a[1] for b in rs)
            c += [len(g_runs), len(p_runs), sum(hit(a, p_runs) for a in g_runs), sum(hit(b, g_runs) for b in p_runs), 0, 0]
            fr += [g_on.sum(), p_on.sum(), (g_on & p_on).sum()]
    f = lambda a, b: a / b if b else np.nan
    rec, prec = f(c[2], c[0]), f(c[3], c[1])
    return {"n": int(c[0]), "rec": rec, "prec": prec, "f1": f(2 * rec * prec, rec + prec),
            "frec": f(fr[2], fr[0]), "fprec": f(fr[2], fr[1])}


def show(name, r):
    print(f"{name:32s}{r['n']:6d}{r['rec']:8.3f}{r['prec']:7.3f}{r['f1']:7.3f}{r['frec']:9.3f}{r['fprec']:7.3f}")


def main():
    split = json.loads(SPLIT.read_text())
    dev, test = [], []
    for part, vids in ((dev, split["dev"]), (test, split["test"])):
        for k, vid in enumerate(vids, 1):
            print(f"video {vid} ({k}/{len(vids)})", flush=True)
            part.append(load(vid))
    head = f"{'':32s}{'blinks':>6s}{'rec':>8s}{'prec':>7s}{'F1':>7s}{'frame R':>9s}{'P':>7s}"
    print("\nDEV (blinks = annotated closure events)\n" + head)
    res = {n: evaluate(dev, n) for n in VARIANTS}
    for n, r in res.items():
        show(n, r)
    best = max(res, key=lambda n: -1 if np.isnan(res[n]["f1"]) else res[n]["f1"])
    sweep = {rel: evaluate(dev, best, rel) for rel in (0.4, 0.5, 0.6, 0.7)}
    print(f"\nchosen on dev: {best}\nthreshold sweep (closed = below this share of the typical open level)")
    for rel, r in sweep.items():
        show(f"  {rel:.1f}", r)
    rel = max(sweep, key=lambda k: -1 if np.isnan(sweep[k]["f1"]) else sweep[k]["f1"])
    print("\nTEST\n" + head)
    show("tool today (one pair, 0.5)", evaluate(test, VARIANTS[0]))
    show(f"{best}, 0.5", evaluate(test, best))
    show(f"{best}, {rel:.1f}", evaluate(test, best, rel))


if __name__ == "__main__":
    main()