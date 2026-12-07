"""
side_by_side.py - Vidéo de comparaison « détection seule » vs « suivi ».

  Gauche : le détecteur tourne à CHAQUE image, sans suivi.
           -> les boîtes clignotent, disparaissent pendant les occlusions,
              et aucun visage n'a d'identité.
  Droite : notre suiveur (détection toutes les 5 images + flot optique +
           Kalman + hongrois + ré-ID) -> boîtes stables, identifiants constants.

Usage : python side_by_side.py [--source demo/demo_input.mp4] [--output demo/comparaison.mp4]
"""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

from face_tracking.drawing import draw_tracks
from face_tracking.pipeline import Config, open_source, to_h264


def title_bar(img, text, sub, color):
    bar = np.full((52, img.shape[1], 3), 30, np.uint8)
    cv2.rectangle(bar, (0, 0), (6, 52), color, -1)
    cv2.putText(bar, text, (16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, sub, (16, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 190, 190), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=os.path.join("demo", "demo_input.mp4"))
    ap.add_argument("--output", default=os.path.join("demo", "comparaison.mp4"))
    ap.add_argument("--downscale", type=float, default=1.0)
    ap.add_argument("--detect-every", type=int, default=5)
    a = ap.parse_args()

    cfg = Config(downscale=a.downscale, detect_every=a.detect_every)
    detector, tracker = cfg.make_detector(), cfg.make_tracker()
    cap = open_source(a.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    tmp = a.output + ".tmp.mp4"
    writer, i, missing = None, 0, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = detector.detect(frame)                              # chaque image (gauche)
        left, right = frame.copy(), frame.copy()
        for x, y, w, h, _ in dets:
            cv2.rectangle(left, (x, y), (x + w, y + h), (255, 255, 255), 2)
            cv2.putText(left, "?", (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
        tracks = tracker.update(frame, dets if i % cfg.detect_every == 0 else None)
        draw_tracks(right, tracks, show_points=False)

        left = title_bar(left, "Detection seule (chaque image)",
                         f"{len(dets)} visage(s) detecte(s) - aucune identite", (200, 200, 200))
        right = title_bar(right, f"Suivi : {cfg.describe()}",
                          f"{len(tracks)} visage(s) suivi(s) - {tracker.n_ids} ID au total",
                          (224, 125, 37))
        sep = np.full((left.shape[0], 6, 3), 255, np.uint8)
        out = np.hstack([left, sep, right])
        if writer is None:
            writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (out.shape[1], out.shape[0]))
        writer.write(out)
        i += 1
    cap.release()
    if writer:
        writer.release()
        if not to_h264(tmp, a.output):
            os.replace(tmp, a.output)
        elif os.path.exists(tmp):
            os.remove(tmp)
    print(f"Vidéo de comparaison : {a.output} ({i} images)")


if __name__ == "__main__":
    main()
