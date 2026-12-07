"""
detector.py - Détection de visages image par image.

Deux "backends" sont proposés :
  * "haar"  : cascade de Haar (Viola-Jones, 2001). Rapide, sans GPU,
              fichier XML fourni dans models/. Backend par défaut.
  * "yunet" : petit réseau de neurones (CNN) d'OpenCV (cv2.FaceDetectorYN).
              Plus précis (visages de profil, éclairage difficile) mais il
              faut télécharger le modèle .onnx (voir README).

Les deux renvoient la même chose : une liste de détections
    (x, y, w, h, score)
en pixels, dans le repère de l'image d'origine.
"""

from __future__ import annotations

import os
from typing import List, Tuple

import cv2
import numpy as np

Detection = Tuple[int, int, int, int, float]  # x, y, w, h, score

# Dossier models/ à la racine du projet
_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
HAAR_PATH = os.path.join(_MODELS_DIR, "haarcascade_frontalface_default.xml")
YUNET_PATH = os.path.join(_MODELS_DIR, "face_detection_yunet_2023mar.onnx")


class FaceDetector:
    """Détecteur de visages avec une interface unique : detect(frame)."""

    def __init__(self, backend: str = "haar", min_size: int = 40,
                 scale_factor: float = 1.1, min_neighbors: int = 6,
                 score_threshold: float = 0.7, downscale: float = 1.0):
        """
        backend         : "haar" ou "yunet"
        min_size        : taille minimale d'un visage (pixels, image d'origine)
        scale_factor    : (Haar) pas entre deux échelles de la pyramide (1.1 = +10 %)
        min_neighbors   : (Haar) nb de détections voisines exigées -> moins de faux positifs
        score_threshold : (YuNet) score de confiance minimal
        downscale       : on réduit l'image avant détection pour aller plus vite
                          (ex. 0.5 = moitié). Les boîtes sont remises à l'échelle.
        """
        self.backend = backend
        self.min_size = min_size
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.score_threshold = score_threshold
        self.downscale = downscale

        if backend == "haar":
            path = HAAR_PATH
            if not os.path.exists(path):  # repli : cascade livrée avec opencv-python
                path = os.path.join(getattr(cv2, "data", None).haarcascades,
                                    "haarcascade_frontalface_default.xml")
            if not hasattr(cv2, "CascadeClassifier"):
                raise ImportError(
                    "Votre OpenCV (version %s) n'a pas CascadeClassifier (OpenCV 5 l'a retiré).\n"
                    "Corrigez avec :\n"
                    "  pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python\n"
                    "  pip install \"opencv-python<5\"" % cv2.__version__)
            self._haar = cv2.CascadeClassifier(path)
            if self._haar.empty():
                raise FileNotFoundError(f"Cascade de Haar introuvable : {path}")
        elif backend == "yunet":
            if not os.path.exists(YUNET_PATH):
                raise FileNotFoundError(
                    f"Modèle YuNet introuvable : {YUNET_PATH}\n"
                    "Téléchargez-le (voir README) ou utilisez --backend haar.")
            self._yunet = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320),
                                                    score_threshold, 0.3, 5000)
        else:
            raise ValueError("backend doit être 'haar' ou 'yunet'")

    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Détecte les visages dans une image BGR. Renvoie [(x, y, w, h, score), ...]."""
        s = self.downscale
        small = frame if s == 1.0 else cv2.resize(frame, None, fx=s, fy=s,
                                                  interpolation=cv2.INTER_AREA)
        if self.backend == "haar":
            dets = self._detect_haar(small)
        else:
            dets = self._detect_yunet(small)
        # retour au repère de l'image d'origine
        return [(int(x / s), int(y / s), int(w / s), int(h / s), sc) for x, y, w, h, sc in dets]

    def _detect_haar(self, img: np.ndarray) -> List[Detection]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)          # normalise le contraste (aide Haar)
        ms = max(12, int(self.min_size * self.downscale))
        rects = self._haar.detectMultiScale(gray, scaleFactor=self.scale_factor,
                                            minNeighbors=self.min_neighbors,
                                            minSize=(ms, ms))
        # Haar ne donne pas de score : on met 1.0
        return [(int(x), int(y), int(w), int(h), 1.0) for (x, y, w, h) in rects]

    def _detect_yunet(self, img: np.ndarray) -> List[Detection]:
        h, w = img.shape[:2]
        self._yunet.setInputSize((w, h))
        _, faces = self._yunet.detect(img)
        out: List[Detection] = []
        if faces is not None:
            ms = self.min_size * self.downscale
            for f in faces:  # f = [x, y, w, h, 5 points de repère (10 valeurs), score]
                x, y, bw, bh = f[:4]
                if bw >= ms and bh >= ms:
                    out.append((int(x), int(y), int(bw), int(bh), float(f[-1])))
        return out
