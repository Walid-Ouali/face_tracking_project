"""
reid.py - Ré-identification par l'apparence.

Problème : un visage qui disparaît trop longtemps (sortie de l'image, longue
occlusion) perd sa piste ; quand il revient, il reçoit un NOUVEL identifiant.

Solution : on mémorise une "signature" d'apparence de chaque piste. Quand une
nouvelle piste est confirmée, on la compare aux pistes perdues récemment ;
si elle ressemble assez à l'une d'elles, elle récupère son ancien identifiant.

Signature utilisée : histogramme couleur HSV (teinte x saturation) de la zone
tête + épaules (visage, cheveux, haut du vêtement). Simple, rapide, sans
modèle à télécharger. Comparaison : distance de Bhattacharyya (0 = identique,
1 = totalement différent).
Pour une vraie reconnaissance faciale, on remplacerait cette signature par un
"embedding" de réseau de neurones (ex. SFace d'OpenCV).
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def appearance_signature(frame: np.ndarray, box) -> Optional[np.ndarray]:
    """Histogramme HSV normalisé de la zone tête (boîte élargie) + épaules."""
    H, W = frame.shape[:2]
    x, y, w, h = map(float, box)
    # zone élargie : cheveux au-dessus, épaules en dessous
    x0, x1 = int(x - 0.25 * w), int(x + 1.25 * w)
    y0, y1 = int(y - 0.3 * h), int(y + 1.6 * h)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
    return hist


def signature_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.compareHist(a.astype(np.float32), b.astype(np.float32),
                                 cv2.HISTCMP_BHATTACHARYYA))


def update_signature(old: Optional[np.ndarray], new: Optional[np.ndarray],
                     alpha: float = 0.2) -> Optional[np.ndarray]:
    """Moyenne glissante : la signature s'adapte lentement (éclairage, pose)."""
    if new is None:
        return old
    if old is None:
        return new
    return (1 - alpha) * old + alpha * new
