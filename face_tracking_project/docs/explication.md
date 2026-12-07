---
lang: fr
---

\begin{center}{\Large\bfseries Détection de visages et suivi image par image — Explication}\\[2pt]
{\small Comment fonctionne le projet · Yassine Ezziani · Décembre 2026}\end{center}

# 1. Principe

On **détecte** les visages toutes les N images (N = 5), car c'est l'étape coûteuse. Entre deux détections, on les **suit** par flot optique, ce qui coûte peu. À chaque détection, on **associe** les nouvelles boîtes aux visages déjà suivis pour conserver leurs identifiants.

![Vidéo de démonstration : (a) suivi de deux visages ; (b) ID 2 caché par le pilier pendant que ID 3 apparaît ; (c) ID 2 réapparaît et récupère son identifiant ; (d) option d'anonymisation.](../demo/images_cles.png){width=78%}

# 2. Détection : la cascade de Haar (Viola-Jones)

Une **caractéristique de Haar** compare des zones claires et sombres (les yeux sont plus sombres que les joues). L'**image intégrale** calcule la somme d'un rectangle en 4 lectures. **AdaBoost** choisit les meilleures caractéristiques, rangées en **cascade** : une fenêtre qui échoue à un étage est rejetée aussitôt, ce qui élimine le fond très vite. On balaie toutes les positions et toutes les tailles (`scaleFactor` = 1,1). `minNeighbors` = 6 exige plusieurs détections voisines, ce qui réduit les fausses alarmes. **YuNet** (option) est un petit réseau de neurones, plus robuste sur les visages de profil ou mal éclairés.

# 3. Suivi image par image

**Flot optique (Lucas-Kanade).** Dans chaque boîte, on choisit des coins faciles à suivre (Shi-Tomasi, points jaunes). On cherche ensuite leur petit déplacement d'une image à l'autre (version pyramidale). Une **vérification aller-retour** élimine les points qui ne reviennent pas à leur départ. Le déplacement de la boîte est la **médiane** des déplacements, qui ignore les points aberrants.

**Filtre de Kalman.** L'état est $[c_x, c_y, w, h]$ avec les vitesses associées. À chaque image, il **prédit** la boîte (vitesse constante) puis la **corrige** avec la mesure disponible : une détection (très fiable) ou le flot optique (moins fiable). Son gain dose la confiance accordée à la prédiction et à la mesure. Si le visage est caché, la prédiction seule fait avancer la boîte.

**Association.** On mesure le recouvrement de deux boîtes par l'$\text{IoU} = \frac{\text{aire}(A \cap B)}{\text{aire}(A \cup B)}$. L'**algorithme hongrois** choisit l'affectation pistes ↔ détections qui maximise la somme des IoU (seuil 0,3). Il est plus sûr que l'appariement glouton quand deux visages sont proches.

**Gestion des pistes.** Une détection non associée crée une piste *tentative*. Après 3 détections, la piste est confirmée et reçoit un ID ; si elle disparaît avant, c'était un faux positif. Une piste non retrouvée pendant 5 détections est supprimée.

**Ré-identification.** Une signature d'apparence (histogramme couleur HSV de la tête et des épaules) est mémorisée pour chaque piste perdue pendant 300 images. Une nouvelle piste qui lui ressemble (distance de Bhattacharyya < 0,35) **récupère l'ancien identifiant**.

# 4. Applications

`--blur` **pixellise tous les visages**, y compris ceux en cours de confirmation (anonymisation, RGPD). `--stats` produit le nombre de personnes, le temps à l'écran de chaque ID, une frise temporelle et une carte de chaleur des positions. `side_by_side.py` crée une vidéo « détection seule / suivi » côte à côte. `app.py` est une interface web Streamlit : on dépose une vidéo, on règle les paramètres, puis on télécharge les résultats.

# 5. Évaluation sur la vidéo de démonstration

La vidéo (10 s, 3 visages, un pilier qui cache un visage 3,4 s, une barre qui en cache un autre 0,5 s) est fournie avec sa **vérité terrain**. `evaluate.py` compare six versions. Le **MOTA**, score standard du suivi multi-objets, vaut :
$$\text{MOTA} = 1 - \frac{\text{oublis} + \text{fausses alarmes} + \text{changements d'ID}}{\text{nombre de visages visibles}}$$

| Version (vrai nombre de personnes : 3) | Img/s | IDs | Chgts d'ID | Précision | Rappel | MOTA |
|------------------------------------|------|-----|------|-------|------|------|
| Détection seule, chaque image | 50 | 25 | 22 | 100 % | 88 % | 84 % |
| V1 : flot optique + glouton | 127 | 4 | 1 | 100 % | 84 % | 83 % |
| V2 : + Kalman + hongrois | 124 | 4 | 1 | 100 % | 84 % | 83 % |
| **V3 finale : + ré-identification** | **130** | **3** | **0** | 100 % | 84 % | 84 % |
| V3, détection à chaque image | 37 | 3 | 0 | 100 % | 91 % | 91 % |
| V3, détection toutes les 10 images | 169 | 3 | 0 | 95 % | 75 % | 71 % |

**À retenir.** Sans suivi, il n'y a **aucune identité stable** : 25 IDs et 22 changements pour 3 personnes. Le suivi est **2,6 fois plus rapide** et réduit les changements d'ID à 1. La ré-identification les ramène à **0** (3 IDs, exactement le nombre réel de personnes). N règle le compromis vitesse / rappel : détecter plus souvent trouve plus vite les visages qui apparaissent ou réapparaissent. Sur cette vidéo simple, Kalman + hongrois donnent le même score que V1 ; leur intérêt apparaît quand les visages se croisent de près ou changent de vitesse.

![Comparaison des six versions (sortie de `evaluate.py`).](../demo/evaluation/evaluation.png){width=100%}

![Statistiques (`--stats`) : temps passé à l'écran par chaque identifiant. L'interruption de l'ID 2 correspond au pilier.](../demo/stats/timeline.png){width=72%}

# 6. Limites et suites possibles

Haar rate les visages de profil, inclinés ou sombres (→ YuNet). La signature couleur peut confondre deux personnes habillées pareil (→ embedding de reconnaissance faciale, par exemple SFace : principe de DeepSORT). Un visage qui réapparaît n'est flouté qu'à sa première détection. Les mesures ci-dessus viennent d'une vidéo synthétique : les refaire sur une vraie vidéo (jeu de données QMUL avec vérité terrain) serait la prochaine étape.
