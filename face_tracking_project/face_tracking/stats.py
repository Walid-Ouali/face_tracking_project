"""
stats.py - Statistiques à partir des trajectoires (fichier CSV ou lignes en mémoire).

  * compute_stats() : nombre de personnes, temps d'apparition de chaque ID,
                      nombre maximal de visages en même temps...
  * plot_timeline() : frise « qui est à l'écran, et quand »
  * plot_heatmap()  : carte de chaleur des positions des visages
"""

from __future__ import annotations

import csv
from collections import defaultdict
from typing import Dict, List, Optional

import cv2
import numpy as np

from .drawing import PALETTE_HEX

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"


def read_rows(path: str) -> List[list]:
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return [[int(d["frame"]), int(d["track_id"]), int(d["x"]), int(d["y"]),
                 int(d["w"]), int(d["h"]), d.get("state", "")] for d in r]


def compute_stats(rows: List[list], fps: float, n_frames: int) -> Dict:
    per_id = defaultdict(list)
    per_frame = defaultdict(int)
    for f, tid, x, y, w, h, *_ in rows:
        per_id[tid].append((f, x, y, w, h))
        per_frame[f] += 1
    people = {}
    for tid, lst in sorted(per_id.items()):
        frames = [l[0] for l in lst]
        people[tid] = {
            "premiere_image": min(frames),
            "derniere_image": max(frames),
            "images": len(frames),
            "secondes_a_l_ecran": round(len(frames) / fps, 2),
            "taille_moyenne_px": round(float(np.mean([l[3] for l in lst])), 1),
        }
    return {
        "images_totales": n_frames,
        "duree_s": round(n_frames / fps, 2),
        "personnes_differentes": len(people),
        "max_visages_simultanes": max(per_frame.values()) if per_frame else 0,
        "images_avec_visage_pct": round(100 * len(per_frame) / max(1, n_frames), 1),
        "par_identifiant": people,
    }


def format_stats(st: Dict) -> str:
    lines = [f"Durée analysée          : {st['duree_s']} s ({st['images_totales']} images)",
             f"Personnes différentes   : {st['personnes_differentes']}",
             f"Max visages simultanés  : {st['max_visages_simultanes']}",
             f"Images avec un visage   : {st['images_avec_visage_pct']} %", "",
             "ID   à l'écran   de l'image  à l'image   taille moy.",]
    for tid, p in st["par_identifiant"].items():
        lines.append(f"{tid:<4} {p['secondes_a_l_ecran']:>6.2f} s   {p['premiere_image']:>9}"
                     f"   {p['derniere_image']:>9}   {p['taille_moyenne_px']:>7.1f} px")
    return "\n".join(lines)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.title.set_color(TEXT)


def plot_timeline(rows: List[list], fps: float, n_frames: int, path: str) -> None:
    """Frise : une ligne par identifiant, un segment quand il est à l'écran."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per_id = defaultdict(list)
    for f, tid, *_ in rows:
        per_id[tid].append(f)
    ids = sorted(per_id)
    fig, ax = plt.subplots(figsize=(8, 0.5 + 0.45 * max(1, len(ids))), dpi=150)
    for k, tid in enumerate(ids):
        fr = sorted(set(per_id[tid]))
        segs, start, prev = [], fr[0], fr[0]          # regroupe les images consécutives
        for f in fr[1:]:
            if f != prev + 1:
                segs.append((start / fps, (prev - start + 1) / fps))
                start = f
            prev = f
        segs.append((start / fps, (prev - start + 1) / fps))
        ax.broken_barh(segs, (k - 0.3, 0.6), color=PALETTE_HEX[(tid - 1) % len(PALETTE_HEX)])
        ax.text(n_frames / fps + 0.1, k, f"{len(fr) / fps:.1f} s", va="center",
                fontsize=9, color=TEXT_2)
    ax.set_yticks(range(len(ids)), [f"ID {i}" for i in ids])
    ax.set_xlim(0, n_frames / fps)
    ax.set_xlabel("temps (s)", color=TEXT_2, fontsize=9)
    ax.set_title("Présence de chaque visage à l'écran", fontsize=11, loc="left")
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def heatmap_image(rows: List[list], background: np.ndarray, sigma: float = 18.0) -> np.ndarray:
    """Carte de chaleur des centres des visages, superposée à une image de la vidéo."""
    H, W = background.shape[:2]
    acc = np.zeros((H, W), np.float32)
    for _, _, x, y, w, h, *_ in rows:
        cx, cy = int(x + w / 2), int(y + h / 2)
        if 0 <= cx < W and 0 <= cy < H:
            acc[cy, cx] += 1
    acc = cv2.GaussianBlur(acc, (0, 0), sigma)
    if acc.max() > 0:
        acc = np.sqrt(acc / acc.max())   # racine : les passages rapides restent visibles
    # échelle séquentielle à une seule teinte (bleu clair -> bleu foncé)
    light, dark = np.array([250, 230, 200], np.float32), np.array([120, 50, 10], np.float32)
    color = light[None, None] * (1 - acc[..., None]) + dark[None, None] * acc[..., None]
    alpha = np.clip(acc * 1.4, 0, 0.85)[..., None]
    base = cv2.cvtColor(cv2.cvtColor(background, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    base = (base * 0.6 + 255 * 0.4).astype(np.float32)          # fond atténué
    out = base * (1 - alpha) + color * alpha
    return out.astype(np.uint8)


def save_all(rows: List[list], fps: float, n_frames: int, background: Optional[np.ndarray],
             out_dir: str) -> Dict:
    """Écrit stats.txt, stats.json, timeline.png et heatmap.png dans out_dir."""
    import json
    import os
    os.makedirs(out_dir, exist_ok=True)
    st = compute_stats(rows, fps, n_frames)
    with open(os.path.join(out_dir, "stats.txt"), "w", encoding="utf-8") as f:
        f.write(format_stats(st) + "\n")
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2, ensure_ascii=False)
    if rows:
        plot_timeline(rows, fps, n_frames, os.path.join(out_dir, "timeline.png"))
        if background is not None:
            cv2.imwrite(os.path.join(out_dir, "heatmap.png"), heatmap_image(rows, background))
    return st
