---
lang: fr
---

\begin{center}{\Large\bfseries Cahier des charges — Détection et suivi de visages image par image}\\[2pt]
{\small Projet de vision par ordinateur (Python / OpenCV) · Yassine Ezziani · Décembre 2026}\end{center}

# 1. Contexte et objectif

Dans une vidéo, détecter les visages sur chaque image séparément ne suffit pas. On ne sait pas que le visage de l'image *t* est **le même** que celui de l'image *t+1*, la détection rate des visages (flou, occlusion) et elle coûte cher. **Objectif :** à partir d'une vidéo ou d'une webcam, détecter les visages, les **suivre d'une image à l'autre** avec un **identifiant stable**, retrouver l'identifiant d'un visage qui revient, puis exploiter le résultat : vidéo annotée, anonymisation, statistiques et évaluation chiffrée.

**Périmètre.** *Inclus :* visages de face, plusieurs visages, webcam et fichiers vidéo, CPU uniquement, interface web locale. *Exclu :* reconnaissance d'identité (savoir *qui* est la personne), flux réseau, application mobile, entraînement d'un nouveau modèle.

# 2. Exigences fonctionnelles

| Réf. | Exigence | Priorité |
|----|--------------------------------------------------------------------------|----------|
| F1 | Lire une webcam ou un fichier vidéo (`.mp4`, `.avi`, `.mov`, `.mkv`). | Obligatoire |
| F2 | Détecter les visages : cascade de Haar (défaut) ou réseau YuNet (option). | Obligatoire |
| F3 | Suivre chaque visage entre deux détections par flot optique (Lucas-Kanade). | Obligatoire |
| F4 | Prédire le mouvement avec un filtre de Kalman ; associer pistes et détections par IoU et algorithme hongrois. | Obligatoire |
| F5 | Identifiant unique et stable ; gérer apparitions, disparitions et occlusions courtes. | Obligatoire |
| F6 | Ré-identifier un visage qui revient après une longue absence (signature d'apparence). | Souhaitable |
| F7 | Anonymiser : pixelliser tous les visages (`--blur`). | Souhaitable |
| F8 | Statistiques : nombre de personnes, temps à l'écran par ID, frise temporelle, carte de chaleur. | Souhaitable |
| F9 | Sorties : vidéo annotée (H.264), CSV des trajectoires, vidéo comparative « détection seule / suivi ». | Obligatoire |
| F10 | Évaluation automatique de plusieurs versions (précision, rappel, changements d'ID, MOTA, FPS). | Obligatoire |
| F11 | Interface web (Streamlit) : dépôt d'une vidéo, réglages, résultats, téléchargements. | Souhaitable |

# 3. Exigences non fonctionnelles

| Réf. | Exigence | Critère de validation |
|----|------------------------------|---------------------------------------------------|
| NF1 | Temps réel sans GPU | ≥ 25 images/s en 640×360, détection toutes les 5 images |
| NF2 | Stabilité des identifiants | 0 changement d'ID sur la vidéo de démonstration |
| NF3 | Portabilité | Windows / Linux / macOS, Python ≥ 3.9, OpenCV 4.x |
| NF4 | Qualité du code | Modules séparés, commentés en français, 10 tests `pytest` |
| NF5 | Vie privée | Traitement 100 % local, rien n'est envoyé sur Internet |

# 4. Choix techniques et architecture

| Élément | Choix | Justification |
|----------|---------------------------|------------------------------------------|
| Langage / bibliothèque | Python 3, OpenCV, NumPy, SciPy | Standard en vision, détecteurs et flot optique intégrés |
| Détection | Haar (Viola-Jones), YuNet en option | Haar : rapide, modèle fourni ; YuNet : plus robuste |
| Suivi | Lucas-Kanade + Kalman + hongrois (type SORT) | Peu coûteux, méthode de référence en suivi multi-objets |
| Ré-identification | Histogramme couleur HSV | Sans modèle à télécharger, rapide |
| Interface | Streamlit | Interface web en quelques lignes de Python |

`face_tracking/` regroupe `detector.py`, `tracker.py`, `kalman.py`, `matching.py`, `reid.py`, `stats.py`, `drawing.py` et `pipeline.py`. Les programmes sont `main.py` (ligne de commande), `app.py` (web), `evaluate.py`, `side_by_side.py` et `make_demo_video.py`. Pour chaque image : lire → détecter (si n° image mod N = 0) → prédire, associer, mettre à jour → dessiner et enregistrer.

# 5. Planning (4 semaines)

| Semaine | Tâches | Livrable |
|-------|----------------------------------------------------------|------------------|
| 1 | Étude (Haar, flot optique, IoU, Kalman), installation, lecture vidéo | Squelette du projet |
| 2 | Détection + premier suiveur (flot optique, glouton) | Version V1 |
| 3 | Kalman, algorithme hongrois, ré-identification, tests | Versions V2 et V3 |
| 4 | Vidéo de démo avec vérité terrain, évaluation, statistiques, flou, interface, rapport | Projet final |

# 6. Critères de recette

1. `python -m pytest -q` : les 10 tests passent.
2. Sur la vidéo de démonstration (3 visages, 1 longue et 1 courte occlusion) : **3 identifiants exactement, 0 changement d'ID**, le visage caché retrouve son identifiant.
3. Vitesse ≥ 25 images/s sur CPU (mesuré : ≈ 130 images/s).
4. `evaluate.py` produit le tableau et le graphique comparatifs ; `streamlit run app.py` fonctionne.

**Limites acceptées :** visages de profil peu détectés par Haar ; la ré-identification par couleur peut confondre deux personnes habillées pareil.
