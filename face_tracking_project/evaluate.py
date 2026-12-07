"""
evaluate.py - Évaluation chiffrée : on compare plusieurs versions du suiveur.

Pour chaque configuration on mesure :
  * FPS            : vitesse (détection + suivi, sans affichage)
  * IDs créés      : nombre d'identifiants (idéal = nombre réel de personnes)
Si une vérité terrain est fournie (demo/ground_truth.csv) :
  * Précision      : part des boîtes affichées qui sont de vrais visages
  * Rappel         : part des visages visibles qui sont suivis
  * ID switches    : nb de fois où un visage change d'identifiant (0 = parfait)
  * MOTA           : 1 - (oublis + fausses alarmes + ID switches) / nb de visages
                     (score standard du suivi multi-objets, 100 % = parfait)

Usage :
    python evaluate.py                                     # vidéo de démo + vérité terrain
    python evaluate.py --video ma_video.mp4 --no-gt        # sans vérité terrain (FPS, IDs)
Sorties (dossier --out, défaut demo/evaluation) : results.csv, results.md, evaluation.png
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections import defaultdict

import cv2
import numpy as np

from face_tracking import FaceDetector, FaceTracker
from face_tracking.matching import iou, iou_matrix
from face_tracking.detector import YUNET_PATH

CONFIGS = [
    # nom, détection toutes les N images, paramètres du suiveur
    ("Détection seule (chaque image)", 1,
     dict(motion="velocity", matcher="greedy", use_flow=False, reid=False, max_missed=0, min_hits=1)),
    ("V1 : flot optique + glouton", 5,
     dict(motion="velocity", matcher="greedy", use_flow=True, reid=False)),
    ("V2 : + Kalman + hongrois", 5,
     dict(motion="kalman", matcher="hungarian", use_flow=True, reid=False)),
    ("V3 finale : + ré-identification", 5,
     dict(motion="kalman", matcher="hungarian", use_flow=True, reid=True)),
    ("V3, détection à chaque image", 1,
     dict(motion="kalman", matcher="hungarian", use_flow=True, reid=True)),
    ("V3, détection toutes les 10 images", 10,
     dict(motion="kalman", matcher="hungarian", use_flow=True, reid=True)),
]


def load_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    if not frames:
        raise SystemExit(f"Vidéo illisible : {path}")
    return frames


def load_gt(path):
    gt = defaultdict(list)          # frame -> [(gt_id, box, visible)]
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            gt[int(r["frame"])].append((int(r["gt_id"]),
                                        tuple(float(r[k]) for k in "xywh"), r["visible"] == "1"))
    return gt


def run(frames, backend, every, params):
    det = FaceDetector(backend)
    tr = FaceTracker(**params)
    out = []
    t0 = time.perf_counter()
    for i, f in enumerate(frames):
        dets = det.detect(f) if i % every == 0 else None
        out.append([(t.track_id, t.as_tuple()) for t in tr.update(f, dets)])
    fps = len(frames) / (time.perf_counter() - t0)
    return out, fps, tr.n_ids


def score(tracks_per_frame, gt, thr=0.3):
    """Précision, rappel, ID switches, MOTA (appariement hongrois par image)."""
    from scipy.optimize import linear_sum_assignment
    tp = fp = fn = idsw = n_gt = 0
    last_id = {}
    for i, tracks in enumerate(tracks_per_frame):
        vis = [(g, b) for g, b, v in gt.get(i, []) if v]
        hidden = [b for g, b, v in gt.get(i, []) if not v]
        n_gt += len(vis)
        matched_t = set()
        if tracks and vis:
            m = iou_matrix([b for _, b in tracks], [b for _, b in vis])
            for r, c in zip(*linear_sum_assignment(-m)):
                if m[r, c] >= thr:
                    matched_t.add(r)
                    tp += 1
                    gid, tid = vis[c][0], tracks[r][0]
                    if gid in last_id and last_id[gid] != tid:
                        idsw += 1
                    last_id[gid] = tid
        fn += len(vis) - sum(1 for r in matched_t)
        for r, (_, b) in enumerate(tracks):
            if r in matched_t:
                continue
            # piste qui suit un visage caché : ni juste ni fausse (zone ignorée)
            if any(iou(b, h) >= thr for h in hidden):
                continue
            fp += 1
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, n_gt)
    mota = 1 - (fn + fp + idsw) / max(1, n_gt)
    return dict(precision=prec, rappel=rec, id_switches=idsw, mota=mota,
                faux_positifs=fp, oublis=fn)


def plot(results, path, has_gt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [("fps", "Vitesse (images/s)", "{:.0f}"), ("ids", "Identifiants créés", "{:d}")]
    if has_gt:
        metrics = [("mota", "MOTA (%)  — plus haut = mieux", "{:.0f}"),
                   ("id_switches", "Changements d'ID  — 0 = parfait", "{:d}")] + metrics
    names = [r["config"] for r in results]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics) + 2.6, 0.45 * len(names) + 1.2),
                             dpi=150, sharey=True)
    for k, (ax, (key, title, fmt)) in enumerate(zip(axes, metrics)):
        vals = [r[key] * (100 if key == "mota" else 1) for r in results]
        ax.barh(range(len(names)), vals, height=0.6, color="#257de0")
        for y, v in enumerate(vals):
            ax.text(v, y, " " + fmt.format(int(round(v)) if fmt == "{:d}" else v),
                    va="center", fontsize=8, color="#191919")
        ax.set_title(title, fontsize=9, loc="left", color="#191919")
        ax.set_xlim(0, max(vals + [1]) * 1.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#e5e5e5")
        ax.tick_params(colors="#666666", labelsize=8)
        ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=os.path.join("demo", "demo_input.mp4"))
    ap.add_argument("--gt", default=os.path.join("demo", "ground_truth.csv"))
    ap.add_argument("--no-gt", action="store_true")
    ap.add_argument("--out", default=os.path.join("demo", "evaluation"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    frames = load_frames(a.video)
    gt = None if a.no_gt or not os.path.exists(a.gt) else load_gt(a.gt)
    configs = [(n, "haar", e, p) for n, e, p in CONFIGS]
    if os.path.exists(YUNET_PATH):
        configs.append(("V3 avec YuNet", "yunet", 5, CONFIGS[3][2]))

    results = []
    for name, backend, every, params in configs:
        tracks, fps, n_ids = run(frames, backend, every, params)
        r = dict(config=name, fps=fps, ids=n_ids)
        if gt:
            r.update(score(tracks, gt))
        results.append(r)
        print(f"{name:<38} {fps:6.0f} FPS  IDs={n_ids}"
              + (f"  MOTA={r['mota']:.0%}  IDsw={r['id_switches']}  P={r['precision']:.0%}"
                 f"  R={r['rappel']:.0%}" if gt else ""))

    keys = list(results[0].keys())
    with open(os.path.join(a.out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(results)

    head = ["Configuration", "FPS", "IDs"] + (["Précision", "Rappel", "ID sw.", "MOTA"] if gt else [])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in results:
        cells = [r["config"], f"{r['fps']:.0f}", str(r["ids"])]
        if gt:
            cells += [f"{r['precision']:.0%}", f"{r['rappel']:.0%}", str(r["id_switches"]),
                      f"{r['mota']:.0%}"]
        lines.append("| " + " | ".join(cells) + " |")
    if gt:
        n_true = len({g for v in gt.values() for g, _, _ in v})
        lines.append(f"\nNombre réel de personnes : {n_true}")
    md = "\n".join(lines)
    with open(os.path.join(a.out, "results.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    plot(results, os.path.join(a.out, "evaluation.png"), bool(gt))
    print("\n" + md + f"\n\nRésultats écrits dans {a.out}/")


if __name__ == "__main__":
    main()
