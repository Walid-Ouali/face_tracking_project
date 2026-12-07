"""
main.py - Programme principal : détection + suivi de visages (ligne de commande).

Exemples :
    python main.py                                        # webcam 0
    python main.py --source demo/demo_input.mp4 --output demo/demo_output.mp4 --stats demo/stats
    python main.py --source video.mp4 --downscale 0.5 --blur --output anonyme.mp4
    python main.py --source video.mp4 --motion velocity --matcher greedy --no-reid   # version simple

Touches : q / Échap = quitter, espace = pause, p = points on/off, b = flou on/off.
"""

from __future__ import annotations

import argparse
import csv
import os

import cv2

from face_tracking.pipeline import Config, open_source, process, to_h264, track_rows


def parse_args():
    ap = argparse.ArgumentParser(description="Détection et suivi de visages image par image")
    ap.add_argument("--source", default="0", help="index de webcam (0, 1...) ou chemin d'une vidéo")
    ap.add_argument("--output", default=None, help="vidéo annotée à enregistrer (.mp4)")
    ap.add_argument("--csv", default=None, help="CSV des positions (frame, track_id, x, y, w, h, state)")
    ap.add_argument("--stats", default=None, metavar="DOSSIER",
                    help="écrit statistiques + frise + carte de chaleur dans ce dossier")
    ap.add_argument("--backend", choices=["haar", "yunet"], default="haar")
    ap.add_argument("--detect-every", type=int, default=5, help="détecteur toutes les N images")
    ap.add_argument("--downscale", type=float, default=1.0, help="réduction avant détection (ex. 0.5)")
    ap.add_argument("--min-size", type=int, default=40, help="taille minimale d'un visage (px)")
    ap.add_argument("--max-missed", type=int, default=5, help="détections ratées tolérées")
    ap.add_argument("--motion", choices=["kalman", "velocity"], default="kalman")
    ap.add_argument("--matcher", choices=["hungarian", "greedy"], default="hungarian")
    ap.add_argument("--no-flow", action="store_true", help="désactiver le flot optique")
    ap.add_argument("--no-reid", action="store_true", help="désactiver la ré-identification")
    ap.add_argument("--blur", action="store_true", help="anonymiser : pixelliser les visages")
    ap.add_argument("--show-detections", action="store_true", help="détections brutes en blanc")
    ap.add_argument("--no-display", action="store_true", help="pas de fenêtre (serveur, WSL)")
    return ap.parse_args()


def main():
    a = parse_args()
    cfg = Config(backend=a.backend, detect_every=a.detect_every, downscale=a.downscale,
                 min_size=a.min_size, max_missed=a.max_missed, motion=a.motion,
                 matcher=a.matcher, use_flow=not a.no_flow, reid=not a.no_reid,
                 blur=a.blur, show_detections=a.show_detections)
    try:
        cap = open_source(a.source)
    except IOError as e:
        raise SystemExit(str(e))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0

    tracker = cfg.make_tracker()
    writer, tmp_out = None, None
    rows, samples, n = [], [], 0

    for res in process(cap, cfg, tracker):
        n = res.index + 1
        rows += track_rows(res)
        if res.index % 10 == 0 and len(samples) < 40:
            samples.append(res.raw)          # pour le fond de la carte de chaleur

        if a.output:
            if writer is None:
                h, w = res.frame.shape[:2]
                tmp_out = a.output + ".tmp.mp4"
                writer = cv2.VideoWriter(tmp_out, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
            writer.write(res.frame)

        if not a.no_display:
            cv2.imshow("Detection et suivi de visages", res.frame)
            key = cv2.waitKey(1) & 0xFF
            while key == ord(" "):                      # pause
                key = cv2.waitKey(0) & 0xFF
                if key == ord(" "):
                    break
            if key in (ord("q"), 27):
                break
            if key == ord("p"):
                cfg.show_points = not cfg.show_points
            if key == ord("b"):
                cfg.blur = not cfg.blur

    cap.release()
    cv2.destroyAllWindows()

    if writer:
        writer.release()
        # H.264 si possible (lisible partout), sinon on garde le fichier mp4v
        if not to_h264(tmp_out, a.output):
            os.replace(tmp_out, a.output)
        elif os.path.exists(tmp_out):
            os.remove(tmp_out)
        print(f"Vidéo annotée : {a.output}")

    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "track_id", "x", "y", "w", "h", "state"])
            w.writerows(rows)
        print(f"Trajectoires  : {a.csv}")

    if a.stats:
        from face_tracking.stats import format_stats, save_all
        import numpy as np
        # fond = médiane de quelques images : les visages qui bougent s'effacent
        background = np.median(np.stack(samples), axis=0).astype(np.uint8) if samples else None
        st = save_all(rows, fps_in, n, background, a.stats)
        print(f"Statistiques  : {a.stats}/ (stats.txt, stats.json, timeline.png, heatmap.png)\n")
        print(format_stats(st))

    print(f"\nTerminé : {n} images, {tracker.n_ids} identifiant(s), "
          f"{tracker.n_reid} ré-identification(s).")


if __name__ == "__main__":
    main()
