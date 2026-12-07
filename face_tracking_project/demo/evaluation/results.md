| Configuration | FPS | IDs | Précision | Rappel | ID sw. | MOTA |
|---|---|---|---|---|---|---|
| Détection seule (chaque image) | 50 | 25 | 100% | 88% | 22 | 84% |
| V1 : flot optique + glouton | 127 | 4 | 100% | 84% | 1 | 83% |
| V2 : + Kalman + hongrois | 124 | 4 | 100% | 84% | 1 | 83% |
| V3 finale : + ré-identification | 130 | 3 | 100% | 84% | 0 | 84% |
| V3, détection à chaque image | 37 | 3 | 100% | 91% | 0 | 91% |
| V3, détection toutes les 10 images | 169 | 3 | 95% | 75% | 0 | 71% |

Nombre réel de personnes : 3
