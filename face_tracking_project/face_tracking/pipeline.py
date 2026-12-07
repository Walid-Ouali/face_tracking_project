"""
pipeline.py - La boucle complète « lire -> détecter -> suivre -> dessiner »,
partagée par main.py (ligne de commande), app.py (interface Streamlit),
side_by_side.py et evaluate.py.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Iterator, List, Optional

import cv2
import numpy as np

from .detector import FaceDetector
from .drawing import blur_faces, draw_detections, draw_hud, draw_tracks
from .tracker import FaceTracker, Track


@dataclass
class Config:
    backend: str = "haar"          # "haar" | "yunet"
    detect_every: int = 5          # le détecteur tourne toutes les N images
    downscale: float = 1.0         # réduction de l'image avant détection
    min_size: int = 40             # taille minimale d'un visage (px)
    max_missed: int = 5            # détections ratées tolérées
    motion: str = "kalman"         # "kalman" | "velocity"
    matcher: str = "hungarian"     # "hungarian" | "greedy"
    use_flow: bool = True          # flot optique entre deux détections
    reid: bool = True              # ré-identification par l'apparence
    blur: bool = False             # anonymiser (pixelliser) les visages
    show_points: bool = True
    show_detections: bool = False
    show_trail: bool = True
    hud: bool = True

    def make_detector(self) -> FaceDetector:
        return FaceDetector(self.backend, min_size=self.min_size, downscale=self.downscale)

    def make_tracker(self) -> FaceTracker:
        return FaceTracker(motion=self.motion, matcher=self.matcher, use_flow=self.use_flow,
                           reid=self.reid, max_missed=self.max_missed)

    def describe(self) -> str:
        return (f"{self.backend} /{self.detect_every} | {self.motion} + {self.matcher}"
                + (" + flot" if self.use_flow else "") + (" + re-ID" if self.reid else ""))


@dataclass
class FrameResult:
    index: int
    frame: np.ndarray               # image annotée
    raw: np.ndarray                 # image d'origine
    tracks: List[Track]
    detections: Optional[list]      # None si le détecteur n'a pas tourné
    det_ms: float
    fps: float


def open_source(src) -> cv2.VideoCapture:
    src = str(src)
    cap = cv2.VideoCapture(int(src)) if src.isdigit() else cv2.VideoCapture(src)
    if not cap.isOpened():
        raise IOError(f"Impossible d'ouvrir la source : {src}")
    return cap


def process(cap: cv2.VideoCapture, cfg: Config, tracker: Optional[FaceTracker] = None
            ) -> Iterator[FrameResult]:
    """Générateur : traite la vidéo image par image et renvoie chaque résultat."""
    detector = cfg.make_detector()
    tracker = tracker or cfg.make_tracker()
    idx, fps, t_prev, det_ms = 0, 0.0, time.time(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw = frame.copy()

        detections = None
        if idx % cfg.detect_every == 0:                    # détection toutes les N images
            t0 = time.time()
            detections = detector.detect(frame)
            det_ms = (time.time() - t0) * 1000
        tracks = tracker.update(frame, detections)          # suivi à CHAQUE image

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if idx else 1 / max(now - t_prev, 1e-6)
        t_prev = now

        if cfg.blur:
            # on floute TOUT : pistes confirmées, tentatives et détections brutes
            boxes = [t.box for t in tracker.tracks] + [d[:4] for d in (detections or [])]
            blur_faces(frame, boxes)
        if cfg.hud:
            draw_hud(frame, [
                f"Image {idx} | {fps:.0f} FPS | {cfg.backend} /{cfg.detect_every} ({det_ms:.0f} ms)",
                f"{cfg.motion} + {cfg.matcher}" + (" + flot" if cfg.use_flow else "")
                + (" + re-ID" if cfg.reid else ""),
                f"Visages: {len(tracks)}  IDs: {tracker.n_ids}  re-ID: {tracker.n_reid}"
                + ("  <- DETECTION" if detections is not None else ""),
            ])
        if cfg.show_detections and detections:
            draw_detections(frame, detections)
        draw_tracks(frame, tracks, cfg.show_points and not cfg.blur, cfg.show_trail)

        yield FrameResult(idx, frame, raw, tracks, detections, det_ms, fps)
        idx += 1


def track_rows(res: FrameResult) -> list:
    """Lignes CSV pour une image : frame, track_id, x, y, w, h, state."""
    return [[res.index, t.track_id, *map(int, t.box), t.state] for t in res.tracks]


def to_h264(src: str, dst: str) -> bool:
    """
    Ré-encode en H.264 (lisible dans un navigateur / PowerPoint).
    Utilise le ffmpeg fourni par le paquet imageio-ffmpeg. Renvoie False si absent.
    """
    import subprocess
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return False
    r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", dst], capture_output=True)
    return r.returncode == 0


__all__ = ["Config", "FrameResult", "open_source", "process", "track_rows", "to_h264", "asdict"]
