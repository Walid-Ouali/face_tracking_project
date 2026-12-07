"""
make_demo_video.py - Fabrique une vidéo de test (10 s) AVEC sa vérité terrain.

Scénario (640x360, 25 images/s, 250 images) :
  * visage A : traverse de gauche à droite en haut et grossit ;
               il passe derrière un grand PILIER pendant ≈ 1,7 s (longue
               occlusion : la piste est perdue -> test de la ré-identification) ;
  * visage B : traverse de droite à gauche en bas et rapetisse ;
               une barre grise le cache 0,5 s (courte occlusion) ;
  * visage C : entre par la gauche à t = 4,5 s (apparition d'un nouveau visage).
Le fond texturé bouge lentement (le flot optique doit l'ignorer).

Les visages viennent de l'image d'exemple "astronaut" de scikit-image (photo
NASA, domaine public), retournée et teintée pour obtenir trois "personnes".

Sorties :
  demo/demo_input.mp4         la vidéo
  demo/ground_truth.csv       position réelle de chaque visage à chaque image
                              (frame, gt_id, x, y, w, h, visible)
                              visible = 0 si le visage est caché à plus de 50 %
"""

from __future__ import annotations

import argparse
import csv
import os

import cv2
import numpy as np

W, H, FPS, SECONDS = 640, 360, 25, 10
FACE_IN_SPRITE = (42, 41, 95, 95)    # boîte du visage dans le recadrage (mesurée avec Haar)
PILLAR = (285, 0, 465, 188)          # x0, y0, x1, y1 (toujours présent)
BAR = (245, 190, 345, 360)           # barre qui cache B entre 6,0 et 6,5 s


def load_sprites():
    try:
        from skimage import data
    except ImportError:
        raise SystemExit("Installez scikit-image : pip install scikit-image")
    face = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)[25:235, 135:315]   # 210 x 180
    a = face
    b = cv2.flip(face, 1)
    b = cv2.addWeighted(b, 0.7, np.full_like(b, (160, 60, 0)), 0.3, 0)          # teinte bleue
    g = cv2.cvtColor(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    c = cv2.addWeighted(g, 0.75, np.full_like(g, (20, 120, 200)), 0.25, 0)      # sépia / orange
    return a, b, c


def background(t: float) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = 90 + 40 * np.sin((xx + 30 * t) / 45.0)
    g = 110 + 30 * np.sin((yy - 20 * t) / 60.0)
    b = 140 + 30 * np.cos((xx + yy) / 80.0)
    return np.dstack([b, g, r]).clip(0, 255).astype(np.uint8)


def paste(dst, sprite, cx, cy, scale, flipped=False):
    """Colle le sprite centré en (cx, cy) ; renvoie la boîte du visage (x, y, w, h)."""
    s = cv2.resize(sprite, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = s.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xa < xb and ya < yb:
        dst[ya:yb, xa:xb] = s[ya - y0:yb - y0, xa - x0:xb - x0]
    fx, fy, fw, fh = FACE_IN_SPRITE
    if flipped:
        fx = sprite.shape[1] - fx - fw
    return (x0 + fx * scale, y0 + fy * scale, fw * scale, fh * scale)


def visible_fraction(box, occluders):
    """Part de la boîte visible (dans l'image et non cachée)."""
    x, y, w, h = box
    m = np.zeros((H, W), np.uint8)
    x0, y0, x1, y1 = int(x), int(y), int(x + w), int(y + h)
    m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 1
    inside = m.sum()
    for (a0, b0, a1, b1) in occluders:
        m[b0:b1, a0:a1] = 0
    return m.sum() / max(1.0, w * h) if inside else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=os.path.join("demo", "demo_input.mp4"))
    ap.add_argument("--gt", default=os.path.join("demo", "ground_truth.csv"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    face_a, face_b, face_c = load_sprites()
    out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    gt_rows = []
    n = FPS * SECONDS
    for i in range(n):
        t = i / FPS
        u = i / (n - 1)
        frame = background(t)
        faces = {}
        faces[1] = paste(frame, face_a, 70 + 520 * u, 105 + 15 * np.sin(2 * np.pi * u),
                         0.72 + 0.2 * u)
        faces[2] = paste(frame, face_b, 570 - 470 * u, 268 + 12 * np.cos(3 * np.pi * u),
                         0.9 - 0.2 * u, flipped=True)
        if t >= 4.5:
            k = min(1.0, (t - 4.5) / 2.0)                     # entre puis ralentit
            faces[3] = paste(frame, face_c, -70 + 220 * k, 100, 0.8)

        occluders = [PILLAR]
        cv2.rectangle(frame, PILLAR[:2], PILLAR[2:], (60, 60, 60), -1)
        if 6.0 <= t < 6.5:
            cv2.rectangle(frame, BAR[:2], BAR[2:], (90, 90, 90), -1)
            occluders.append(BAR)

        for gid, box in faces.items():
            vis = visible_fraction(box, occluders) >= 0.5
            gt_rows.append([i, gid, *[round(v, 1) for v in box], int(vis)])
        out.write(frame)
    out.release()

    with open(args.gt, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "gt_id", "x", "y", "w", "h", "visible"])
        w.writerows(gt_rows)
    print(f"Vidéo : {args.output} ({n} images)  |  vérité terrain : {args.gt}")


if __name__ == "__main__":
    main()
