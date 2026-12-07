"""Détection de visages et suivi image par image (OpenCV)."""

from .detector import FaceDetector
from .kalman import KalmanBox
from .matching import greedy_match, hungarian_match, iou
from .tracker import FaceTracker, Track

__all__ = ["FaceDetector", "FaceTracker", "Track", "KalmanBox",
           "iou", "greedy_match", "hungarian_match"]
