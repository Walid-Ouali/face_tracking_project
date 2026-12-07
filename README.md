# face_tracking_project
# Détection et suivi de visages image par image (Python / OpenCV)

Détecte les visages dans une vidéo ou une webcam et les suit d'une image à l'autre avec un **identifiant stable**. Méthode de type **SORT** : détection (Haar ou YuNet) toutes les N images, flot optique de Lucas-Kanade entre deux détections, filtre de Kalman, association par l'algorithme hongrois, puis **ré-identification** des visages qui reviennent. Le projet propose aussi l'**anonymisation**, des **statistiques**, une **évaluation chiffrée** et une **interface web**.

![comparaison](demo/comparaison.gif)

## Contenu

| Fichier | Rôle |
|---|---|
| `docs/cahier_des_charges.pdf` | Cahier des charges (2 pages) |
| `docs/explication.pdf` | Fonctionnement + résultats de l'évaluation (2 pages) |
| `main.py` | Programme principal (ligne de commande) |
| `app.py` | Interface web Streamlit |
| `evaluate.py` | Compare 6 versions : précision, rappel, changements d'ID, MOTA, FPS |
| `side_by_side.py` | Vidéo « détection seule / suivi » côte à côte |
| `make_demo_video.py` | Génère la vidéo de démo et sa vérité terrain |
| `face_tracking/` | `detector`, `tracker`, `kalman`, `matching`, `reid`, `stats`, `drawing`, `pipeline` |
| `demo/` | Vidéos (entrée, sortie, floutée, comparaison), CSV, `stats/`, `evaluation/` |
| `tests/` | 10 tests unitaires (`python -m pytest -q`) |

## Installation

```bash
pip install -r requirements.txt
```
Il faut **OpenCV 4.x** (`opencv-python<5`) : OpenCV 5 a retiré la cascade de Haar du paquet de base.

## Utilisation

```bash
# Webcam  (q = quitter, espace = pause, p = points, b = flou)
python main.py

# Une vidéo : vidéo annotée + positions + statistiques
python main.py --source video.mp4 --output resultat.mp4 --csv positions.csv --stats stats

# Anonymiser une vidéo
python main.py --source video.mp4 --blur --output anonyme.mp4

# Vidéo comparative
python side_by_side.py --source video.mp4 --output comparaison.mp4

# Évaluation (vidéo de démo avec vérité terrain)
python evaluate.py

# Interface web
streamlit run app.py
```

Options utiles : `--downscale 0.5` (vidéos HD), `--min-size 20` (petits visages), `--detect-every N`, `--max-missed N`, `--motion kalman|velocity`, `--matcher hungarian|greedy`, `--no-flow`, `--no-reid`, `--backend haar|yunet`.

**YuNet (optionnel, plus précis)** : télécharger `face_detection_yunet_2023mar.onnx` depuis le dépôt GitHub `opencv/opencv_zoo` (`models/face_detection_yunet`) et le placer dans `models/`.

## Résultats (vidéo de démonstration, 3 personnes)

| Version | Img/s | IDs | Changements d'ID | MOTA |
|---|---|---|---|---|
| Détection seule | 50 | 25 | 22 | 84 % |
| V1 : flot optique + glouton | 127 | 4 | 1 | 83 % |
| V2 : + Kalman + hongrois | 124 | 4 | 1 | 83 % |
| **V3 : + ré-identification** | **130** | **3** | **0** | 84 % |
