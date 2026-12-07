"""
Tests unitaires (pytest) : python -m pytest -q

On teste la logique sans caméra :
  * IoU et appariement ;
  * un "visage" synthétique (carré texturé) qui se déplace doit garder le même ID ;
  * deux objets -> deux IDs différents ;
  * une piste disparue est supprimée après max_missed détections ratées.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from face_tracking import FaceTracker, greedy_match, iou  # noqa: E402

rng = np.random.default_rng(0)
PATCH = rng.integers(0, 255, (60, 60, 3), dtype=np.uint8)  # texture riche en coins


def frame_with(*positions):
    f = np.full((240, 320, 3), 100, np.uint8)
    for x, y in positions:
        f[y:y + 60, x:x + 60] = PATCH
    return f


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert abs(iou((0, 0, 10, 10), (5, 0, 10, 10)) - 50 / 150) < 1e-9


def test_greedy_match():
    m, ut, ud = greedy_match([(0, 0, 10, 10), (50, 50, 10, 10)],
                             [(52, 50, 10, 10), (1, 0, 10, 10), (200, 200, 5, 5)], 0.3)
    assert sorted(m) == [(0, 1), (1, 0)]
    assert ut == [] and ud == [2]


def test_same_id_while_moving_with_sparse_detection():
    tr = FaceTracker(min_hits=1)
    ids = set()
    for k in range(30):
        x, y = 20 + 4 * k, 50 + 2 * k
        det = [(x, y, 60, 60, 1.0)] if k % 5 == 0 else None  # détection 1 image sur 5
        tracks = tr.update(frame_with((x, y)), det)
        assert len(tracks) == 1
        ids.add(tracks[0].track_id)
        bx, by = tracks[0].box[:2]
        assert abs(bx - x) < 6 and abs(by - y) < 6, "le flot optique doit suivre le carré"
    assert ids == {1}


def test_two_objects_two_ids():
    tr = FaceTracker(min_hits=1)
    tracks = tr.update(frame_with((10, 10), (200, 150)), [(10, 10, 60, 60, 1), (200, 150, 60, 60, 1)])
    assert sorted(t.track_id for t in tracks) == [1, 2]


def test_track_removed_after_max_missed():
    tr = FaceTracker(min_hits=1, max_missed=2)
    tr.update(frame_with((50, 50)), [(50, 50, 60, 60, 1)])
    empty = frame_with()
    for _ in range(3):
        tr.update(empty, [])
    assert tr.confirmed() == []


# ---------------------------------------------------------------- nouvelles briques
from face_tracking import KalmanBox, hungarian_match  # noqa: E402
from face_tracking.reid import appearance_signature, signature_distance  # noqa: E402
from face_tracking.stats import compute_stats  # noqa: E402
from face_tracking.drawing import blur_faces  # noqa: E402


def test_kalman_learns_velocity():
    kf = KalmanBox((0, 0, 50, 50))
    for k in range(1, 15):
        kf.predict()
        kf.update((5 * k, 0, 50, 50))
    vx, vy = kf.velocity
    assert abs(vx - 5) < 1 and abs(vy) < 0.5
    pred = kf.predict()
    assert abs(pred[0] - 75) < 3          # il prolonge le mouvement


def test_hungarian_beats_greedy():
    # le glouton prend d'abord le meilleur couple (0,0) et laisse la piste 1 orpheline ;
    # le hongrois trouve l'affectation qui apparie tout le monde.
    tracks = [(0, 0, 10, 10), (6, 0, 10, 10)]
    dets = [(3, 0, 10, 10), (-4, 0, 10, 10)]
    g, _, _ = greedy_match(tracks, dets, 0.2)
    h, _, _ = hungarian_match(tracks, dets, 0.2)
    assert len(h) == 2 and len(h) >= len(g)


def test_reid_signature():
    red = np.zeros((200, 200, 3), np.uint8); red[:] = (0, 0, 200)
    red2 = red.copy(); red2[::7] = (0, 0, 180)
    blue = np.zeros((200, 200, 3), np.uint8); blue[:] = (200, 0, 0)
    box = (60, 60, 60, 60)
    a, b, c = (appearance_signature(img, box) for img in (red, red2, blue))
    assert signature_distance(a, b) < signature_distance(a, c)


def test_reid_keeps_id_after_long_absence():
    tr = FaceTracker(min_hits=1, max_missed=1)
    tr.update(frame_with((50, 50)), [(50, 50, 60, 60, 1)])
    for _ in range(4):                     # le visage disparaît : piste supprimée
        tr.update(frame_with(), [])
    assert tr.confirmed() == []
    tracks = tr.update(frame_with((200, 100)), [(200, 100, 60, 60, 1)])
    assert tracks[0].track_id == 1 and tracks[0].reidentified


def test_stats_and_blur():
    rows = [[f, 1, 10, 10, 50, 50, "D"] for f in range(50)] + \
           [[f, 2, 100, 10, 50, 50, "F"] for f in range(25, 50)]
    st = compute_stats(rows, 25.0, 50)
    assert st["personnes_differentes"] == 2 and st["max_visages_simultanes"] == 2
    assert st["par_identifiant"][1]["secondes_a_l_ecran"] == 2.0
    img = frame_with((50, 50))
    before = img[60:100, 60:100].std()
    blur_faces(img, [(50, 50, 60, 60)])
    assert img[60:100, 60:100].std() < before
