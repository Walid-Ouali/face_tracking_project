"""drawing.py - Affichage des résultats (boîtes, identifiants, trajectoires, infos)."""

from __future__ import annotations

from typing import List, Sequence

import cv2
import numpy as np

from .tracker import Track

_STATE_TXT = {"D": "detecte", "F": "flot optique", "P": "predit"}


# Palette catégorielle (même ordre que les graphiques de stats.py) : ID 1 = bleu,
# ID 2 = orange, ID 3 = vert d'eau... Une couleur suit toujours le même identifiant.
PALETTE_HEX = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
               "#6a4ce2", "#ec4647"]


def color_for(track_id: int) -> tuple:
    """Couleur BGR stable pour chaque identifiant."""
    h = PALETTE_HEX[(track_id - 1) % len(PALETTE_HEX)].lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def blur_faces(frame: np.ndarray, boxes, margin: float = 0.2, pixel: int = 12) -> None:
    """Anonymisation : pixellise chaque visage (boîte élargie de 20 %)."""
    H, W = frame.shape[:2]
    for x, y, w, h in boxes:
        x0, y0 = int(max(0, x - margin * w)), int(max(0, y - margin * h))
        x1, y1 = int(min(W, x + (1 + margin) * w)), int(min(H, y + (1 + margin) * h))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        roi = frame[y0:y1, x0:x1]
        small = cv2.resize(roi, (max(1, (x1 - x0) // pixel), max(1, (y1 - y0) // pixel)),
                           interpolation=cv2.INTER_LINEAR)
        frame[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0),
                                         interpolation=cv2.INTER_NEAREST)


def draw_tracks(frame: np.ndarray, tracks: Sequence[Track], show_points: bool = True,
                show_trail: bool = True) -> None:
    for t in tracks:
        c = color_for(t.track_id)
        x, y, w, h = map(int, t.box)
        cv2.rectangle(frame, (x, y), (x + w, y + h), c, 2)

        # trajectoire : le trait s'épaissit vers la position récente
        pts = t.history if show_trail else []
        for k in range(1, len(pts)):
            th = 1 + int(3 * k / len(pts))
            cv2.line(frame, pts[k - 1], pts[k], c, th)

        if show_points and t.points is not None:
            for p in t.points.reshape(-1, 2):
                cv2.circle(frame, (int(p[0]), int(p[1])), 2, (0, 255, 255), -1)

        label = f"ID {t.track_id}" + (" (re-ID)" if t.reidentified else "") + f" [{_STATE_TXT.get(t.state, t.state)}]"
        (tw, th_), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        x = max(0, min(x, frame.shape[1] - tw - 6))          # l'étiquette reste dans l'image
        y = max(th_ + 8, y)
        cv2.rectangle(frame, (x, y - th_ - 8), (x + tw + 6, y), c, -1)
        lum = 0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2]          # texte lisible sur la couleur
        ink = (0, 0, 0) if lum > 140 else (255, 255, 255)
        cv2.putText(frame, label, (x + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    ink, 1, cv2.LINE_AA)


def draw_detections(frame: np.ndarray, dets) -> None:
    """Détections brutes en blanc fin (pour comparer détection et suivi)."""
    for x, y, w, h, _ in dets:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 1)


def draw_hud(frame: np.ndarray, lines: List[str]) -> None:
    """Petit panneau d'informations en haut à gauche."""
    # fond semi-transparent pour que le texte reste lisible
    width = max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0] for l in lines)
    x1, y1 = min(frame.shape[1], 14 + width), 8 + 17 * len(lines)
    roi = frame[0:y1, 0:x1]
    roi[:] = (roi * 0.45).astype(roi.dtype)
    y = 18
    for line in lines:
        cv2.putText(frame, line, (7, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        y += 17
