"""Face lock against the full-frame baseline, on the same test videos."""
import json
import sys

import numpy as np

import eval_baseline as eb
from face_lock import FaceLock

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 900


def main():
    eb.FaceEngine = FaceLock
    old = eb.HERE / "data" / "preds" / "mediapipe"
    new = eb.HERE / "data" / "preds" / "facelock"
    new.mkdir(parents=True, exist_ok=True)
    folders = {v.parent.name: v.parent for v in (eb.HERE / "data" / "300VW").rglob("vid.avi")}
    test = json.loads(eb.SPLIT.read_text())["test"]
    before, after = [], []
    for k, vid in enumerate(test, 1):
        print(f"{k}/{len(test)}: {vid}")
        before.append(dict(np.load(old / f"{vid}_{FRAMES}.npz")))
        after.append(eb.predict_video(folders[vid], FRAMES, new / f"{vid}_{FRAMES}.npz"))

    raw = lambda x, f: x
    print(f"\n{'TEST VIDEOS':26s}{'found':>7s}{'NME':>8s}{'PCK05':>8s}{'PCK08':>8s}{'PCK10':>8s}"
          f"{'OKS':>7s}{'jitter':>8s}{'blinkR':>8s}{'blinkP':>8s}")
    eb.show("full frame", eb.score(before, raw))
    eb.show("face lock", eb.score(after, raw))
    ms = np.concatenate([v["ms"] for v in after])
    print(f"face lock latency: median {np.median(ms):.1f} ms, p95 {np.percentile(ms, 95):.1f} ms")

    print("\nvideos that changed (found, NME):")
    for vid, a, b in zip(test, before, after):
        x, y = (eb.score([v], raw) for v in (a, b))
        if abs(x["found"] - y["found"]) > 0.02 or abs(x["nme"] - y["nme"]) > 0.005:
            print(f"  {vid}: {x['found']:.2f} -> {y['found']:.2f}, {x['nme']:.4f} -> {y['nme']:.4f}")


if __name__ == "__main__":
    main()