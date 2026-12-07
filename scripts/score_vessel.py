# -*- coding: utf-8 -*-
"""Score retained valid detections using frame-wise one-to-one matching.

Only label-1 input rows enter the reference. Association J uses consecutive-frame
edges; point coverage and MOTA use matched reference detections. This scorer is
separate from the archived stress/PALA evaluator.
"""
import argparse
import csv
import os
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def read_gt(path):
    """返回 frame, track, x, z；只保留 label==1（若无第 9 列则全部保留）。"""
    fs, ts, xs, zs = [], [], [], []
    with open(path, newline="") as fh:
        for row in csv.reader(fh):
            if not row or len(row) < 4:
                continue
            if len(row) >= 9:
                try:
                    if int(float(row[8])) != 1:
                        continue
                except ValueError:
                    pass
            try:
                fs.append(int(float(row[0]))); ts.append(int(float(row[1])))
                xs.append(float(row[2])); zs.append(float(row[3]))
            except ValueError:
                continue
    return (np.asarray(fs), np.asarray(ts),
            np.asarray(xs), np.asarray(zs))


def read_pred(path):
    with open(path, newline="") as fh:
        r = csv.reader(fh)
        h = [c.strip().lower() for c in next(r)]
        cf = h.index("frame")
        ct = (h.index("pred_id") if "pred_id" in h
              else h.index("trackid") if "trackid" in h else h.index("track_id"))
        cx, cz = h.index("x"), h.index("z")
        rows = [row for row in r if row and len(row) > max(cf, ct, cx, cz)]
    return (np.asarray([int(float(x[cf])) for x in rows]),
            np.asarray([int(float(x[ct])) for x in rows]),
            np.asarray([float(x[cx]) for x in rows]),
            np.asarray([float(x[cz]) for x in rows]))


def assign_frame(gx, gz, px, pz, thr):
    """单帧一对一配准：返回长度 len(px) 的数组，元素为 GT 下标或 -1。"""
    out = np.full(len(px), -1, dtype=np.int64)
    if len(px) == 0 or len(gx) == 0:
        return out
    d = np.hypot(px[:, None] - gx[None, :], pz[:, None] - gz[None, :])
    big = thr * 10.0
    cost = np.where(d <= thr, d, big)
    ri, ci = linear_sum_assignment(cost)
    for r, c in zip(ri, ci):
        if d[r, c] <= thr:
            out[r] = c
    return out


def edge_set(frames, ids):
    """同一 id 在相邻帧形成的边，返回 (i, j) 下标对集合。"""
    by = defaultdict(list)
    for i in range(len(frames)):
        by[ids[i]].append(i)
    E = set()
    for idxs in by.values():
        idxs.sort(key=lambda k: frames[k])
        for a, b in zip(idxs[:-1], idxs[1:]):
            if frames[b] - frames[a] == 1:
                E.add((a, b))
    return E


def score_pair(gt_dir, pred_dir, segs, thr):
    st = dict(tp=0, fp=0, fn=0, tp_pt=0, fp_pt=0, fn_pt=0, idsw=0,
              g_tot=0, frames=0)
    for seg in segs:
        gpath = os.path.join(gt_dir, seg)
        ppath = os.path.join(pred_dir, seg)
        if not (os.path.exists(gpath) and os.path.exists(ppath)):
            continue
        gf, gt_, gx, gz = read_gt(gpath)
        pf, pt, px, pz = read_pred(ppath)

        # --- 逐帧一对一配准 ---
        g_by = defaultdict(list)
        for i in range(len(gf)):
            g_by[int(gf[i])].append(i)
        p_by = defaultdict(list)
        for i in range(len(pf)):
            p_by[int(pf[i])].append(i)

        assign = np.full(len(pf), -1, dtype=np.int64)
        for f in sorted(p_by):
            gi = np.asarray(g_by.get(f, []), dtype=np.int64)
            pi = np.asarray(p_by[f], dtype=np.int64)
            if len(gi) == 0:
                continue
            a = assign_frame(gx[gi], gz[gi], px[pi], pz[pi], thr)
            ok = a >= 0
            assign[pi[ok]] = gi[a[ok]]

        matched = assign >= 0
        st["g_tot"] += len(gf)
        st["frames"] += len(g_by)
        st["tp_pt"] += int(matched.sum())
        st["fp_pt"] += int((~matched).sum())
        st["fn_pt"] += int(len(gf) - matched.sum())

        # --- IDSW：同一 GT 轨迹相邻帧被不同 pred id 命中 ---
        by = defaultdict(list)
        for i in range(len(pf)):
            if assign[i] >= 0:
                by[int(gt_[assign[i]])].append((int(pf[i]), int(pt[i])))
        for v in by.values():
            v.sort()
            prev = None
            for f, pid in v:
                if prev is not None and pid != prev[1] and f - prev[0] == 1:
                    st["idsw"] += 1
                prev = (f, pid)

        # --- 边级 ---
        g_edges = edge_set(gf, gt_)
        p_edges = edge_set(pf, pt)
        covered = set()
        for (x, y) in p_edges:
            ga, gb = assign[x], assign[y]
            if ga >= 0 and gb >= 0 and gt_[ga] == gt_[gb] and gf[gb] - gf[ga] == 1:
                covered.add((int(ga), int(gb)))
        tp = len(covered & g_edges)
        st["tp"] += tp
        st["fp"] += len(p_edges) - tp
        st["fn"] += len(g_edges) - tp
    return st


def report(st, name, thr):
    tp, fp, fn = st["tp"], st["fp"], st["fn"]
    j = tp / max(1, tp + fp + fn)
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    n = max(1, st["g_tot"])
    mota = 1.0 - (st["fn_pt"] + st["fp_pt"] + st["idsw"]) / n
    per_k = st["idsw"] / max(1, st["frames"]) * 1000.0
    print(f"[{name}]  thr={thr}  frames={st['frames']}  gt_pts={st['g_tot']:,}")
    print(f"  edge   Jmap {j:.4f}  prec {p:.4f}  rec {r:.4f}"
          f"   (TP {tp:,} FP {fp:,} FN {fn:,})")
    print(f"  point  coverage {st['tp_pt']/n:.4f}  FP {st['fp_pt']:,}  FN {st['fn_pt']:,}"
          f"  IDSW {st['idsw']:,} ({per_k:,.0f}/1k frames)  MOTA {mota:.4f}")
    return dict(jmap=j, precision=p, recall=r, coverage=st["tp_pt"] / n,
                fp=st["fp_pt"], fn=st["fn_pt"], idsw=st["idsw"],
                mota=mota, frames=st["frames"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--thr", type=float, default=1.1)
    ap.add_argument("--name", default="run")
    ap.add_argument("--segs", default="1-8")
    ap.add_argument("--csv", default=None, help="把结果追加写入该 csv")
    a = ap.parse_args()

    if "-" in a.segs:
        lo, hi = a.segs.split("-")
        idxs = range(int(lo), int(hi) + 1)
    else:
        idxs = [int(x) for x in a.segs.split(",")]
    segs = [f"motion_seg{i:02d}.csv" for i in idxs]

    st = score_pair(a.gt, a.pred, segs, a.thr)
    res = report(st, a.name, a.thr)
    if a.csv:
        new = not os.path.exists(a.csv)
        with open(a.csv, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["name", "thr", "jmap", "precision", "recall",
                            "coverage", "fp", "fn", "idsw", "mota", "frames"])
            w.writerow([a.name, a.thr, f"{res['jmap']:.4f}", f"{res['precision']:.4f}",
                        f"{res['recall']:.4f}", f"{res['coverage']:.4f}", res["fp"],
                        res["fn"], res["idsw"], f"{res['mota']:.4f}", res["frames"]])


if __name__ == "__main__":
    main()
