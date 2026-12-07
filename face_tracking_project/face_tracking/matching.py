"""
matching.py - Association entre pistes et détections.

  * iou()            : recouvrement de deux boîtes
  * iou_matrix()     : matrice des IoU pistes x détections
  * greedy_match()   : appariement glouton (le meilleur IoU d'abord)
  * hungarian_match(): appariement OPTIMAL (algorithme hongrois) qui maximise
                       la somme des IoU. Il évite les erreurs du glouton quand
                       deux visages sont proches l'un de l'autre.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

Box = Tuple[float, float, float, float]  # x, y, w, h
MatchResult = Tuple[List[Tuple[int, int]], List[int], List[int]]


def iou(a: Box, b: Box) -> float:
    """Intersection over Union de deux boîtes (x, y, w, h). 0 = disjointes, 1 = identiques."""
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    ix = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    iy = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def iou_matrix(tracks: Sequence[Box], dets: Sequence[Box]) -> np.ndarray:
    m = np.zeros((len(tracks), len(dets)))
    for i, t in enumerate(tracks):
        for j, d in enumerate(dets):
            m[i, j] = iou(t, d)
    return m


def _leftovers(n_t: int, n_d: int, matches) -> MatchResult:
    used_t = {i for i, _ in matches}
    used_d = {j for _, j in matches}
    return (matches, [i for i in range(n_t) if i not in used_t],
            [j for j in range(n_d) if j not in used_d])


def greedy_match(tracks: Sequence[Box], dets: Sequence[Box], threshold: float) -> MatchResult:
    """Appariement glouton par IoU décroissant."""
    m = iou_matrix(tracks, dets)
    pairs = sorted(((m[i, j], i, j) for i in range(len(tracks)) for j in range(len(dets))
                    if m[i, j] >= threshold), reverse=True)
    used_t, used_d, matches = set(), set(), []
    for _, i, j in pairs:
        if i not in used_t and j not in used_d:
            matches.append((i, j))
            used_t.add(i)
            used_d.add(j)
    return _leftovers(len(tracks), len(dets), matches)


def hungarian_match(tracks: Sequence[Box], dets: Sequence[Box], threshold: float) -> MatchResult:
    """
    Algorithme hongrois (Kuhn-Munkres) : trouve l'affectation qui maximise la
    somme totale des IoU. On rejette ensuite les couples dont l'IoU < seuil.
    """
    if len(tracks) == 0 or len(dets) == 0:
        return _leftovers(len(tracks), len(dets), [])
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:  # scipy absent : on retombe sur le glouton
        return greedy_match(tracks, dets, threshold)
    m = iou_matrix(tracks, dets)
    rows, cols = linear_sum_assignment(-m)  # on minimise -IoU = on maximise IoU
    matches = [(int(i), int(j)) for i, j in zip(rows, cols) if m[i, j] >= threshold]
    return _leftovers(len(tracks), len(dets), matches)
