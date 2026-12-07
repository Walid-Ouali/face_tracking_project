"""
kalman.py - Filtre de Kalman pour une boîte (modèle à vitesse constante).

État (8 valeurs)   : [cx, cy, w, h, vcx, vcy, vw, vh]
                      centre, taille, et leurs vitesses (pixels / image)
Mesure (4 valeurs) : [cx, cy, w, h]  (fournie par le détecteur ou le flot optique)

Deux étapes à chaque image :
  predict() : x = F x        P = F P Fᵀ + Q      (on avance d'une image)
  update(z) : K = P Hᵀ (H P Hᵀ + R)⁻¹
              x = x + K (z - H x)   P = (I - K H) P
Le gain K dose automatiquement la confiance entre la prédiction et la mesure :
une mesure bruitée (R grand) corrige peu, une mesure fiable corrige beaucoup.
"""

from __future__ import annotations

import numpy as np


class KalmanBox:
    def __init__(self, box, process_noise: float = 1.0, meas_noise: float = 4.0):
        x, y, w, h = map(float, box)
        self.x = np.array([x + w / 2, y + h / 2, w, h, 0, 0, 0, 0], dtype=float)
        self.P = np.diag([10, 10, 10, 10, 100, 100, 25, 25]).astype(float)  # incertitude initiale
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = 1.0            # position += vitesse
        self.H = np.hstack([np.eye(4), np.zeros((4, 4))])
        q = process_noise
        self.Q = np.diag([q, q, q, q, q / 4, q / 4, q / 10, q / 10])
        self.R_default = meas_noise

    # ------------------------------------------------------------------
    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.x[2:4] = np.maximum(self.x[2:4], 5)  # largeur / hauteur positives
        return self.box()

    def update(self, box, meas_noise: float | None = None) -> np.ndarray:
        x, y, w, h = map(float, box)
        z = np.array([x + w / 2, y + h / 2, w, h])
        r = self.R_default if meas_noise is None else meas_noise
        R = np.eye(4) * r
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(8) - K @ self.H) @ self.P
        return self.box()

    def box(self) -> np.ndarray:
        cx, cy, w, h = self.x[:4]
        return np.array([cx - w / 2, cy - h / 2, w, h])

    @property
    def velocity(self) -> np.ndarray:
        return self.x[4:6].copy()
