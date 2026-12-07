"""
tracker.py - Suivi (tracking) de visages d'une image à la suivante.

Principe ("tracking-by-detection" + flot optique), pour chaque image :

  1) PRÉDICTION : où est passé chaque visage suivi ?
       - flot optique de Lucas-Kanade : on suit des points caractéristiques
         à l'intérieur de la boîte (mesure du mouvement réel) ;
       - modèle de mouvement : "velocity" (vitesse constante, simple) ou
         "kalman" (filtre de Kalman, fusionne prédiction et mesures).
  2) ASSOCIATION (images où le détecteur a tourné) : IoU entre boîtes prédites
     et détections, appariement "greedy" (glouton) ou "hungarian" (optimal).
  3) MISE À JOUR :
       - piste appariée       -> recalée sur la détection ;
       - détection orpheline  -> nouvelle piste "tentative" ;
       - piste non appariée   -> missed + 1, supprimée si trop grand ;
       - piste confirmée (vue min_hits fois) -> reçoit un identifiant, ou
         RÉCUPÈRE l'identifiant d'une piste perdue qui lui ressemble (ré-ID).

Les réglages par défaut correspondent à la version finale :
    FaceTracker(motion="kalman", matcher="hungarian", use_flow=True, reid=True)
La version simple du début s'obtient avec
    FaceTracker(motion="velocity", matcher="greedy", reid=False)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .kalman import KalmanBox
from .matching import greedy_match, hungarian_match, iou
from .reid import appearance_signature, signature_distance, update_signature

__all__ = ["Track", "FaceTracker", "iou", "greedy_match", "hungarian_match"]


@dataclass
class Track:
    track_id: int                        # -1 tant que la piste n'est pas confirmée
    box: np.ndarray                      # [x, y, w, h] en float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    hits: int = 1                        # nb d'appariements à une détection
    missed: int = 0                      # nb de détections ratées d'affilée
    age: int = 0                         # nb d'images depuis la création
    points: Optional[np.ndarray] = None  # points suivis par flot optique (N,1,2)
    history: List[Tuple[int, int]] = field(default_factory=list)
    state: str = "D"                     # D = détecté, F = flot optique, P = prédit
    kf: Optional[KalmanBox] = None
    signature: Optional[np.ndarray] = None
    reidentified: bool = False           # True si l'ID a été récupéré par ré-ID

    @property
    def center(self) -> Tuple[int, int]:
        x, y, w, h = self.box
        return int(x + w / 2), int(y + h / 2)

    def as_tuple(self):
        return tuple(float(v) for v in self.box)


@dataclass
class _LostTrack:
    track_id: int
    signature: np.ndarray
    lost_frame: int


class FaceTracker:
    def __init__(self, motion: str = "kalman", matcher: str = "hungarian",
                 use_flow: bool = True, reid: bool = True,
                 iou_threshold: float = 0.3, max_missed: int = 5, min_hits: int = 3,
                 max_points: int = 40, smoothing: float = 0.6, trail_length: int = 40,
                 reid_threshold: float = 0.35, reid_memory: int = 300):
        """
        motion         : "kalman" ou "velocity"
        matcher        : "hungarian" ou "greedy"
        use_flow       : utiliser le flot optique entre deux détections
        reid           : ré-identifier les visages qui reviennent
        iou_threshold  : IoU minimal pour apparier piste et détection
        max_missed     : détections ratées avant de supprimer une piste
        min_hits       : appariements nécessaires pour confirmer une piste
        smoothing      : (mode velocity) poids de la détection lors du recalage
        reid_threshold : distance d'apparence max pour récupérer un ancien ID (0..1)
        reid_memory    : durée (en images) pendant laquelle on se souvient d'une piste perdue
        """
        assert motion in ("kalman", "velocity") and matcher in ("hungarian", "greedy")
        self.motion, self.matcher, self.use_flow, self.reid = motion, matcher, use_flow, reid
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.min_hits = min_hits
        self.max_points = max_points
        self.smoothing = smoothing
        self.trail_length = trail_length
        self.reid_threshold = reid_threshold
        self.reid_memory = reid_memory

        self.tracks: List[Track] = []
        self.lost: List[_LostTrack] = []
        self.frame_idx = -1
        self.n_reid = 0                       # nb de ré-identifications réussies
        self._next_id = 1
        self._prev_gray: Optional[np.ndarray] = None
        self._lk = dict(winSize=(21, 21), maxLevel=3,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    @property
    def n_ids(self) -> int:
        return self._next_id - 1

    # ------------------------------------------------------------------
    def update(self, frame: np.ndarray,
               detections: Optional[Sequence[Tuple[int, int, int, int, float]]] = None
               ) -> List[Track]:
        """
        À appeler pour CHAQUE image.
        detections : liste (x, y, w, h, score) si le détecteur a tourné, sinon None.
        Renvoie les pistes confirmées.
        """
        self.frame_idx += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape

        # 1) PRÉDICTION
        for t in self.tracks:
            t.age += 1
            self._predict(t, gray)

        # 2) ASSOCIATION  +  3) MISE À JOUR
        if detections is not None:
            det_boxes = [tuple(map(float, d[:4])) for d in detections]
            match = hungarian_match if self.matcher == "hungarian" else greedy_match
            matches, un_t, un_d = match([t.as_tuple() for t in self.tracks], det_boxes,
                                        self.iou_threshold)
            for i, j in matches:
                self._correct(self.tracks[i], np.array(det_boxes[j]), gray, frame)
            for i in un_t:
                self.tracks[i].missed += 1
            for j in un_d:
                box = np.array(det_boxes[j])
                t = Track(-1, box, points=self._seed_points(gray, box))
                if self.motion == "kalman":
                    t.kf = KalmanBox(box)
                if self.reid:
                    t.signature = appearance_signature(frame, box)
                self.tracks.append(t)

        # Confirmation des pistes tentatives (+ ré-identification)
        for t in self.tracks:
            if t.track_id < 0 and t.hits >= self.min_hits:
                self._assign_id(t)

        # Points de suivi trop peu nombreux -> on en cherche d'autres
        if self.use_flow:
            for t in self.tracks:
                if t.points is None or len(t.points) < 6:
                    t.points = self._seed_points(gray, t.box)

        # Suppression des pistes perdues / sorties de l'image
        kept = []
        for t in self.tracks:
            x, y, w, h = t.box
            inside = x + w > 0 and y + h > 0 and x < W and y < H and w > 5 and h > 5
            tentative_failed = t.track_id < 0 and t.missed > 0
            if inside and not tentative_failed and t.missed <= self.max_missed:
                kept.append(t)
            elif t.track_id > 0 and self.reid and t.signature is not None:
                self.lost.append(_LostTrack(t.track_id, t.signature, self.frame_idx))
        self.tracks = kept
        self.lost = [l for l in self.lost if self.frame_idx - l.lost_frame <= self.reid_memory]

        for t in self.tracks:
            t.history.append(t.center)
            del t.history[:-self.trail_length]

        self._prev_gray = gray
        return self.confirmed()

    def confirmed(self) -> List[Track]:
        return [t for t in self.tracks if t.track_id > 0]

    # ------------------------------------------------------------------
    def _assign_id(self, t: Track) -> None:
        """Donne un identifiant : ancien (ré-ID) si l'apparence correspond, sinon nouveau."""
        if self.reid and t.signature is not None and self.lost:
            active = {tr.track_id for tr in self.tracks if tr.track_id > 0}
            cands = [(signature_distance(t.signature, l.signature), k)
                     for k, l in enumerate(self.lost) if l.track_id not in active]
            if cands:
                d, k = min(cands)
                if d < self.reid_threshold:
                    t.track_id = self.lost.pop(k).track_id
                    t.reidentified = True
                    self.n_reid += 1
                    return
        t.track_id = self._next_id
        self._next_id += 1

    def _correct(self, t: Track, det: np.ndarray, gray: np.ndarray, frame: np.ndarray) -> None:
        """Recale une piste sur la détection qui lui a été associée."""
        old_xy = t.box[:2].copy()
        if self.motion == "kalman":
            t.box = t.kf.update(det, meas_noise=2.0)    # détection = mesure fiable
            t.velocity = t.kf.velocity
        else:
            a = self.smoothing
            new_box = a * det + (1 - a) * t.box
            t.velocity = 0.5 * t.velocity + 0.5 * (new_box[:2] - old_xy)
            t.box = new_box
        t.hits += 1
        t.missed = 0
        t.state = "D"
        t.points = self._seed_points(gray, t.box) if self.use_flow else None
        if self.reid:
            t.signature = update_signature(t.signature, appearance_signature(frame, det))

    def _predict(self, t: Track, gray: np.ndarray) -> None:
        """Déplace la boîte de l'image précédente vers l'image courante."""
        flow_box = self._flow_box(t, gray) if self.use_flow else None

        if self.motion == "kalman":
            t.kf.predict()
            if flow_box is not None:
                t.box = t.kf.update(flow_box, meas_noise=6.0)  # flot = mesure un peu moins fiable
                t.state = "F"
            else:
                t.box = t.kf.box()
                t.state = "P"
            t.velocity = t.kf.velocity
        else:
            if flow_box is not None:
                d = flow_box[:2] + flow_box[2:] / 2 - (t.box[:2] + t.box[2:] / 2)
                t.velocity = 0.7 * t.velocity + 0.3 * d
                t.box = flow_box
                t.state = "F"
            else:
                t.box = t.box + np.array([t.velocity[0], t.velocity[1], 0, 0])
                t.state = "P"
        if flow_box is None:
            t.points = None

    def _flow_box(self, t: Track, gray: np.ndarray) -> Optional[np.ndarray]:
        """Mesure le mouvement de la boîte par flot optique (None si pas fiable)."""
        if self._prev_gray is None or t.points is None or len(t.points) < 4:
            return None
        p0 = t.points.astype(np.float32)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, p0, None, **self._lk)
        # vérification aller-retour : un point fiable revient à son point de départ
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev_gray, p1, None, **self._lk)
        fb_err = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 1.0)
        if good.sum() < 4:
            return None
        a, b = p0[good].reshape(-1, 2), p1[good].reshape(-1, 2)
        dx, dy = np.median(b - a, axis=0)                  # translation robuste
        da = np.linalg.norm(a - a.mean(0), axis=1)
        db = np.linalg.norm(b - b.mean(0), axis=1)
        ok = da > 1e-3
        scale = float(np.median(db[ok] / da[ok])) if ok.sum() >= 3 else 1.0
        scale = float(np.clip(scale, 0.9, 1.1))
        t.points = b.reshape(-1, 1, 2)
        x, y, w, h = t.box
        cx, cy = x + w / 2 + dx, y + h / 2 + dy
        w, h = w * scale, h * scale
        return np.array([cx - w / 2, cy - h / 2, w, h])

    def _seed_points(self, gray: np.ndarray, box: np.ndarray) -> Optional[np.ndarray]:
        """Cherche des coins (Shi-Tomasi) dans la zone centrale de la boîte."""
        x, y, w, h = box
        mask = np.zeros_like(gray)
        x0, y0 = int(x + 0.15 * w), int(y + 0.15 * h)
        x1, y1 = int(x + 0.85 * w), int(y + 0.85 * h)
        mask[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 255
        return cv2.goodFeaturesToTrack(gray, maxCorners=self.max_points, qualityLevel=0.01,
                                       minDistance=4, mask=mask, blockSize=5)
