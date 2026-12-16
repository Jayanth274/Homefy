"""Pictures of eyelid disagreements: green = annotated eye points, red = MediaPipe eye points.
8 closures the tool reports that the annotations do not show, then 4 that both agree on.
'tool' and 'annot' = lowest eye opening as a share of the typical open level (1 = fully open, 0 = shut)."""
import json

import cv2
import numpy as np

import eval_eyelid as E
from eval_baseline import HERE, SPLIT
from events import runs

REL, TILE = 0.5, 260


def reported(v, eye):
    valid = ~np.isnan(v["gt"]).any((1, 2)) & ~np.isnan(v["pred"]).any((1, 2))
    if valid.sum() < 60:
        return []
    fps = float(v["fps"])
    t = np.arange(len(valid)) * 1000 / fps
    gv = np.where(valid, E.gt_opening(v["gt"], eye), np.nan)
    pv = np.where(valid, E.opening(v["pred"], eye, E.VARIANTS[0]), np.nan)
    on = lambda x: runs(valid & (x < REL * np.nanpercentile(x[valid], 75)), t, 1000 / fps, 50)
    g_runs, out = on(gv), []
    for a, b in on(pv):
        k = a + int(np.nanargmin(pv[a:b + 1]))
        out.append((any(a <= y and x <= b for x, y in g_runs), k, np.nanmin(pv[a:b + 1]) / np.nanpercentile(pv[valid], 75),
                    np.nanmin(gv[max(a - 2, 0):b + 3]) / np.nanpercentile(gv[valid], 75)))
    return out


def tile(folder, v, eye, k, text):
    cap = cv2.VideoCapture(str(folder / "vid.avi"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return np.zeros((TILE, TILE, 3), np.uint8)
    gt, pr = v["gt"][k], v["pred"][k]
    ids = range(36, 42) if eye == "right" else range(42, 48)
    c = gt[list(ids)].mean(0)
    half = 0.55 * np.linalg.norm(gt[36] - gt[45])
    x0, y0 = int(c[0] - half), int(c[1] - half)
    s = TILE / (2 * half)
    img = cv2.copyMakeBorder(frame, 400, 400, 400, 400, cv2.BORDER_CONSTANT)
    img = cv2.resize(img[y0 + 400:y0 + 400 + int(2 * half), x0 + 400:x0 + 400 + int(2 * half)], (TILE, TILE))
    to = lambda p: (int((p[0] - x0) * s), int((p[1] - y0) * s))
    for i in ids:
        cv2.circle(img, to(gt[i]), 3, (0, 255, 0), -1)
    e = E.EYES[eye]
    for i in (*e["corners"], *[j for q in e["pairs"] for j in q]):
        cv2.circle(img, to(pr[E.COL[i]]), 3, (0, 0, 255), -1)
    cv2.putText(img, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    split = json.loads(SPLIT.read_text())
    rng = np.random.default_rng(0)
    pool = {False: [], True: []}
    for vid in split["test"]:
        v = E.load(vid)
        for eye in E.EYES:
            for match, k, pd_, gd in reported(v, eye):
                if match or gd > 0.6:                    # unmatched ones where the annotations show a partial dip
                    pool[match].append((vid, eye, k, pd_, gd, v))
    picks = [(False, p) for p in rng.permutation(len(pool[False]))[:8]] + [(True, p) for p in rng.permutation(len(pool[True]))[:4]]
    tiles = []
    for match, i in picks:
        vid, eye, k, pd_, gd, v = pool[match][i]
        folder = next((HERE / "data" / "300VW").rglob(vid + "/vid.avi")).parent
        tiles.append(tile(folder, v, eye, k, f"{'AGREE' if match else 'DISAGREE'} {vid} tool {pd_:.2f} annot {gd:.2f}"))
    while len(tiles) % 4:
        tiles.append(np.zeros((TILE, TILE, 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(HERE / "data" / "eyelid_peek.jpg"), sheet)
    print("saved data/eyelid_peek.jpg  (first 8 = disagreements, last 4 = agreements; green = annotated, red = MediaPipe)")


if __name__ == "__main__":
    main()