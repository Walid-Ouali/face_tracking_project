"""
app.py - Interface web (Streamlit) : déposer une vidéo, choisir les réglages,
voir le résultat, les statistiques et télécharger les fichiers.

Lancer :   streamlit run app.py
(le navigateur s'ouvre sur http://localhost:8501)
"""

from __future__ import annotations

import csv
import io
import os
import tempfile

import cv2
import numpy as np
import streamlit as st

from face_tracking.pipeline import Config, open_source, process, to_h264, track_rows
from face_tracking.stats import compute_stats, heatmap_image, plot_timeline

st.set_page_config(page_title="Suivi de visages", layout="wide")
st.title("Détection et suivi de visages")
st.caption("Haar / YuNet + flot optique de Lucas-Kanade + filtre de Kalman + "
           "algorithme hongrois + ré-identification")

# ---------------------------------------------------------------- réglages
with st.sidebar:
    st.header("Réglages")
    backend = st.selectbox("Détecteur", ["haar", "yunet"])
    detect_every = st.slider("Détection toutes les N images", 1, 15, 5)
    downscale = st.select_slider("Réduction avant détection", [0.25, 0.5, 0.75, 1.0], 1.0)
    min_size = st.slider("Taille minimale d'un visage (px)", 15, 120, 40)
    max_missed = st.slider("Détections ratées tolérées", 1, 15, 5)
    motion = st.radio("Modèle de mouvement", ["kalman", "velocity"], horizontal=True)
    matcher = st.radio("Association", ["hungarian", "greedy"], horizontal=True)
    use_flow = st.checkbox("Flot optique", True)
    reid = st.checkbox("Ré-identification", True)
    blur = st.checkbox("Anonymiser (flouter les visages)", False)
    show_det = st.checkbox("Afficher les détections brutes", False)

choice = st.radio("Source", ["Vidéo de démonstration", "Ma vidéo"], horizontal=True)
source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo", "demo_input.mp4")
if choice == "Ma vidéo":
    uploaded = st.file_uploader("Vidéo (.mp4, .avi, .mov, .mkv)",
                                type=["mp4", "avi", "mov", "mkv"])
    source = None
    if uploaded is not None:
        source = os.path.join(tempfile.gettempdir(), "ft_input_" + uploaded.name)
        with open(source, "wb") as f:
            f.write(uploaded.getbuffer())

if st.button("Lancer l'analyse", type="primary", disabled=source is None):
    cfg = Config(backend=backend, detect_every=detect_every, downscale=downscale,
                 min_size=min_size, max_missed=max_missed, motion=motion, matcher=matcher,
                 use_flow=use_flow, reid=reid, blur=blur, show_detections=show_det)
    try:
        cap = open_source(source)
        cfg.make_detector()
    except Exception as e:  # source illisible ou modèle YuNet manquant
        st.error(str(e))
        st.stop()

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    tracker = cfg.make_tracker()
    tmp_raw = os.path.join(tempfile.gettempdir(), "ft_out_raw.mp4")
    tmp_out = os.path.join(tempfile.gettempdir(), "ft_out.mp4")
    writer, rows, samples, n = None, [], [], 0
    bar = st.progress(0.0, text="Analyse en cours...")
    preview = st.empty()

    for res in process(cap, cfg, tracker):
        n = res.index + 1
        rows += track_rows(res)
        if res.index % 10 == 0 and len(samples) < 40:
            samples.append(res.raw)
        if writer is None:
            h, w = res.frame.shape[:2]
            writer = cv2.VideoWriter(tmp_raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(res.frame)
        if res.index % 15 == 0:
            preview.image(cv2.cvtColor(res.frame, cv2.COLOR_BGR2RGB), width=640)
            bar.progress(min(1.0, n / total), text=f"Image {n} / {total}")
    cap.release()
    if writer:
        writer.release()
    preview.empty()
    bar.progress(1.0, text="Terminé")

    video_path = tmp_out if to_h264(tmp_raw, tmp_out) else tmp_raw

    stats = compute_stats(rows, fps, n)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Personnes différentes", stats["personnes_differentes"])
    c2.metric("Max simultanés", stats["max_visages_simultanes"])
    c3.metric("Ré-identifications", tracker.n_reid)
    c4.metric("Durée", f"{stats['duree_s']} s")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Vidéo annotée")
        with open(video_path, "rb") as f:
            video_bytes = f.read()
        st.video(video_bytes)
    with right:
        st.subheader("Temps à l'écran par identifiant")
        st.dataframe([{"ID": k, **v} for k, v in stats["par_identifiant"].items()],
                     hide_index=True)
        if rows:
            tl = os.path.join(tempfile.gettempdir(), "ft_timeline.png")
            plot_timeline(rows, fps, n, tl)
            st.image(tl)
            bg = np.median(np.stack(samples), axis=0).astype(np.uint8)
            st.image(cv2.cvtColor(heatmap_image(rows, bg), cv2.COLOR_BGR2RGB),
                     caption="Carte de chaleur des positions des visages")

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["frame", "track_id", "x", "y", "w", "h", "state"])
    w.writerows(rows)
    d1, d2 = st.columns(2)
    d1.download_button("Télécharger la vidéo annotée", video_bytes, "resultat.mp4", "video/mp4")
    d2.download_button("Télécharger les positions (CSV)", buf.getvalue(), "positions.csv", "text/csv")
