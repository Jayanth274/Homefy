"""Landmark baseline on 300VW: accuracy (NME, PCK, OKS), stability (jitter, blinks), filters,
latency and memory. Predictions are cached so every filter is scored on identical frames."""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

from engine import FaceEngine
from extract_300vw import read_pts

HERE = Path(__file__).resolve().parent
SPLIT = HERE / "models" / "eval_split.json"
# MediaPipe index for each of the 68 annotated points (community mapping; verify with --check)
MP68 = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389,
        71, 63, 105, 66, 107, 336, 296, 334, 293, 301,
        168, 197, 5, 1, 75, 97, 2, 326, 305,
        33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
        61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181,
        78, 82, 13, 312, 308, 317, 14, 87]
EVAL = [8] + list(range(17, 68))  # jaw outline left out: the two layouts define it differently
GROUPS = {"chin": [8], "brows": range(17, 27), "nose": range(27, 36), "eyes": range(36, 48),
          "outer mouth": range(48, 60), "inner mouth": range(60, 68)}
EYES = ((37, 41, 38, 40), (43, 47, 44, 46))  # (upper, lower, upper, lower) per eye
OKS_K = 0.05  # one constant for all points, so OKS here is only comparable between our own runs

def peak_mb():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("peak", "ws", "a", "b", "c", "d", "e", "f")]

        c = Counters()
        c.cb = ctypes.sizeof(c)
        get = ctypes.windll.psapi.GetProcessMemoryInfo
        get.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        cur = ctypes.windll.kernel32.GetCurrentProcess
        cur.restype = wintypes.HANDLE
        get(cur(), ctypes.byref(c), c.cb)
        return c.peak / 2 ** 20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

def load_split(vids, n_dev, n_test):
    """Fixed list of test participants: written once, then reused by every later run."""
    if not SPLIT.exists():
        ids = sorted(vids)
        random.Random(0).shuffle(ids)
        SPLIT.write_text(json.dumps({"dev": sorted(ids[:n_dev]), "test": sorted(ids[n_dev:n_dev + n_test])}))
    return json.loads(SPLIT.read_text())

def predict_video(folder, max_frames, cache):
    if cache.exists():
        return dict(np.load(cache))
    cap = cv2.VideoCapture(str(folder / "vid.avi"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    eng, pred, gt, ms = FaceEngine(), [], [], []
    for i in range(max_frames):
        ok, frame = cap.read()
        if not ok:
            break
        row, pts = eng.process(frame, i * 1000.0 / fps)
        ann = folder / "annot" / f"{i + 1:06d}.pts"
        gt.append(read_pts(ann) if ann.exists() else np.full((68, 2), np.nan))
        pred.append(pts[MP68] if pts is not None else np.full((68, 2), np.nan))
        ms.append(row["proc_ms"])
    cap.release()
    eng.lm.close()
    out = {"pred": np.array(pred), "gt": np.array(gt), "ms": np.array(ms), "fps": np.array(fps)}
    np.savez_compressed(cache, **out)
    return out

def one_euro(x, fps, mincut, beta, dcut=1.0):
    out, dt, prev = x.copy(), 1.0 / fps, None

    def alpha(fc):
        return 1.0 / (1.0 + 1.0 / (2 * np.pi * fc * dt))

    for t in range(len(x)):
        if np.isnan(x[t]).any():
            prev = None
            continue
        if prev is None:
            prev, speed = x[t], np.zeros_like(x[t])
            continue
        iod = max(np.linalg.norm(x[t, 36] - x[t, 45]), 1e-6)
        speed = speed + alpha(dcut) * ((x[t] - prev) / dt - speed)
        a = alpha(mincut + beta * np.linalg.norm(speed, axis=1, keepdims=True) / iod)
        prev = prev + a * (x[t] - prev)
        out[t] = prev
    return out

def kalman(x, fps, q):
    """Constant-velocity filter; q = process noise relative to measurement noise."""
    dt = 30.0 / fps
    F = np.array([[1.0, dt], [0.0, 1.0]])
    Q = q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
    out, state = x.copy(), None
    for t in range(len(x)):
        if np.isnan(x[t]).any():
            state = None
            continue
        if state is None:
            state, P = np.stack([x[t], np.zeros_like(x[t])]), np.eye(2)
            continue
        state = np.tensordot(F, state, 1)
        P = F @ P @ F.T + Q
        K = P[:, 0] / (P[0, 0] + 1.0)
        state = state + K[:, None, None] * (x[t] - state[0])
        P = P - np.outer(K, P[0])
        out[t] = state[0]
    return out

def closed(p, iod, eye):
    u1, l1, u2, l2 = eye
    gap = (np.linalg.norm(p[:, u1] - p[:, l1], axis=1) + np.linalg.norm(p[:, u2] - p[:, l2], axis=1)) / 2 / iod
    if np.isnan(gap).all():
        return np.zeros(len(gap), bool)
    return gap < 0.5 * np.nanpercentile(gap, 75)  # same rule as the eyelid event

def score(videos, filt):
    """Each video counts equally. Frames with no detection count as misses in PCK and OKS."""
    rows, hit, seen = [], 0, [0, 0]
    for v in videos:
        has_gt = ~np.isnan(v["gt"]).any((1, 2))
        pred, gt = filt(v["pred"], float(v["fps"]))[has_gt], v["gt"][has_gt]
        iod = np.linalg.norm(gt[:, 36] - gt[:, 45], axis=1)
        dist = np.linalg.norm(pred - gt, axis=2)
        err = dist[:, EVAL] / iod[:, None]
        found = ~np.isnan(err).any(1)
        area = np.prod(gt.max(1) - gt.min(1), axis=1)
        oks = np.exp(-dist[:, EVAL] ** 2 / (2 * area[:, None] * OKS_K ** 2))
        diff = (pred - gt)[:, EVAL]
        step = np.linalg.norm(np.diff(diff, axis=0), axis=2) / iod[1:, None]
        both = found[1:] & found[:-1] & (np.diff(np.flatnonzero(has_gt)) == 1)
        rows.append([found.mean(), err[found].mean() if found.any() else np.nan,
                     step[both].mean() if both.any() else np.nan, np.nan_to_num(oks).mean()]
                    + [(err <= t).mean() for t in (0.05, 0.08, 0.10)])
        for eye in EYES:
            g, p = closed(gt, iod, eye), closed(pred, iod, eye)
            hit += int((g & p).sum())
            seen[0] += int(g.sum())
            seen[1] += int(p.sum())
    m = np.nanmean(np.array(rows), axis=0)
    keys = ["found", "nme", "jitter", "oks", "pck05", "pck08", "pck10"]
    return {**dict(zip(keys, m)), "blink_recall": hit / seen[0] if seen[0] else np.nan,
            "blink_prec": hit / seen[1] if seen[1] else np.nan}

def per_landmark(videos):
    """bias = steady offset (layout difference, cancels in ratio-to-baseline events);
    scatter = frame-to-frame disagreement (does not cancel). Measured in the face's own axes."""
    offs = []
    for v in videos:
        ok = ~np.isnan(v["gt"]).any((1, 2)) & ~np.isnan(v["pred"]).any((1, 2))
        pred, gt = v["pred"][ok], v["gt"][ok]
        axis = gt[:, 45] - gt[:, 36]
        iod = np.linalg.norm(axis, axis=1)
        c, s = axis[:, 0] / iod, axis[:, 1] / iod
        d = (pred - gt) / iod[:, None, None]
        offs.append(np.stack([d[..., 0] * c[:, None] + d[..., 1] * s[:, None],
                              -d[..., 0] * s[:, None] + d[..., 1] * c[:, None]], axis=2))
    off = np.concatenate(offs)
    nme = np.linalg.norm(off, axis=2).mean(0)
    mean = off.mean(0)
    scatter = np.sqrt(((off - mean) ** 2).sum(2).mean(0))
    print("\nper group     NME   PCK@0.08  PCK@0.10")
    for name, idx in GROUPS.items():
        e = np.linalg.norm(off[:, list(idx)], axis=2)
        print(f"{name:12s}{e.mean():6.3f}{(e <= 0.08).mean():9.3f}{(e <= 0.10).mean():10.3f}")
    print("\n10 worst points (68-point numbering)\npoint   NME   bias  scatter")
    for i in sorted(EVAL, key=lambda j: -nme[j])[:10]:
        print(f"{i:5d}{nme[i]:7.3f}{np.linalg.norm(mean[i]):7.3f}{scatter[i]:8.3f}")

def show(name, r):
    print(f"{name:26s}{r['found']:7.3f}{r['nme']:8.4f}{r['pck05']:8.3f}{r['pck08']:8.3f}{r['pck10']:8.3f}"
          f"{r['oks']:7.3f}{r['jitter']:8.4f}{r['blink_recall']:8.3f}{r['blink_prec']:8.3f}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE / "data" / "300VW"))
    ap.add_argument("--frames", type=int, default=900, help="consecutive frames per video")
    ap.add_argument("--dev", type=int, default=10, help="videos used only to choose filter settings")
    ap.add_argument("--test", type=int, default=30, help="videos used for reported numbers")
    ap.add_argument("--check", action="store_true", help="save one picture to verify the point mapping")
    a = ap.parse_args()

    folders = {v.parent.name: v.parent for v in Path(a.root).rglob("vid.avi") if (v.parent / "annot").is_dir()}
    if not folders:
        raise SystemExit(f"no vid.avi with annot folder under {a.root}")
    if a.check:
        folder = folders[sorted(folders)[0]]
        ok, frame = cv2.VideoCapture(str(folder / "vid.avi")).read()
        eng = FaceEngine()
        _, pts = eng.process(frame, 0)
        eng.lm.close()
        if pts is None:
            raise SystemExit("no face in the first frame of " + folder.name)
        gt = read_pts(folder / "annot" / "000001.pts")
        lo, hi = gt.min(0) - 20, gt.max(0) + 20
        s = 900 / max(hi - lo)
        x0, y0 = np.maximum(lo, 0).astype(int)
        x1, y1 = hi.astype(int)
        view = cv2.resize(frame[y0:y1, x0:x1], None, fx=s, fy=s)
        for points, colour in ((gt, (0, 255, 0)), (pts[MP68], (0, 0, 255))):
            for i in EVAL:
                q = (int((points[i, 0] - x0) * s), int((points[i, 1] - y0) * s))
                cv2.circle(view, q, 3, colour, -1)
                if colour == (0, 255, 0):
                    cv2.putText(view, str(i), (q[0] + 3, q[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, colour, 1)
        (HERE / "data").mkdir(exist_ok=True)
        cv2.imwrite(str(HERE / "data" / "map_check.jpg"), view)
        print("saved data/map_check.jpg  (green = 300VW, red = MediaPipe)")
        return

    split = load_split(folders, a.dev, a.test)
    cache = HERE / "data" / "preds" / "mediapipe"
    cache.mkdir(parents=True, exist_ok=True)
    start_mb, data = peak_mb(), {}
    for part in ("dev", "test"):
        data[part] = []
        for k, vid in enumerate(split[part], 1):
            print(f"{part} {k}/{len(split[part])}: {vid}")
            data[part].append(predict_video(folders[vid], a.frames, cache / f"{vid}_{a.frames}.npz"))
    if not data["dev"] or not data["test"]:
        raise SystemExit("need at least one dev and one test video")

    ms = np.concatenate([v["ms"] for v in data["test"]])
    print(f"\nlatency per frame: median {np.median(ms):.1f} ms, p95 {np.percentile(ms, 95):.1f} ms "
          f"({1000 / ms.mean():.1f} fps, model + measurements only)")
    print(f"peak process memory: {peak_mb():.0f} MB (was {start_mb:.0f} MB before loading the model; "
          "valid only on a run with no cached videos)")

    cands = {"raw": lambda x, f: x}
    for mc in (0.5, 1.0, 2.0, 4.0):
        for b in (0.5, 2.0, 8.0):
            cands[f"one euro mc={mc} b={b}"] = lambda x, f, mc=mc, b=b: one_euro(x, f, mc, b)
    for q in (0.1, 0.5, 2.0, 8.0):
        cands[f"kalman q={q}"] = lambda x, f, q=q: kalman(x, f, q)

    dev = {n: score(data["dev"], fn) for n, fn in cands.items()}
    raw = dev["raw"]
    chosen = ["raw"]
    for kind in ("one euro", "kalman"):  # rule fixed in advance: least jitter without losing accuracy
        ok = [n for n in cands if n.startswith(kind) and dev[n]["nme"] <= raw["nme"] * 1.01
              and not dev[n]["blink_recall"] < raw["blink_recall"] - 0.02 and dev[n]["jitter"] < raw["jitter"]]
        if ok:
            chosen.append(min(ok, key=lambda n: dev[n]["jitter"]))
        else:
            print(f"{kind}: no setting reduced jitter without costing accuracy or blinks")

    print(f"\n{'TEST VIDEOS':26s}{'found':>7s}{'NME':>8s}{'PCK05':>8s}{'PCK08':>8s}{'PCK10':>8s}"
          f"{'OKS':>7s}{'jitter':>8s}{'blinkR':>8s}{'blinkP':>8s}")
    for n in chosen:
        show(n, score(data["test"], cands[n]))
    per_landmark(data["test"])

if __name__ == "__main__":
    main()