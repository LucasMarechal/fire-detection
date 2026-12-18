# Feux de forêt à Fontainebleau · Détection et simulation

**Que peut-on déduire d’une vidéo d’incendie, et que faut-il connaître pour estimer sa propagation ?** Le projet part d’une vue aérienne du massif de Fontainebleau en juillet 2026. YOLO11n localise les flammes et la fumée dans la vidéo. Les relevés météo et les cartes satellites replacent ces observations dans leur contexte. Une simulation interactive permet ensuite de faire varier le vent, l’humidité et la végétation.

Sur le clip de 24 secondes, **YOLO a signalé du feu sur 168 des 241 images analysées et de la fumée sur 77**. Le front de flammes reste repérable sur une grande partie de la séquence. Le panache, pourtant visible à l’œil, échappe régulièrement au détecteur.

## Démonstration en cinq minutes

Ouvrir les notebooks dans [Google Colab](https://colab.research.google.com/) avec **Fichier → Importer le notebook**. Lancer l’entraînement vidéo avant la présentation, puis garder la session ouverte. Le premier passage télécharge les données et entraîne le modèle pendant cinq époques.

| Temps | Action à l’écran | Point à expliquer |
| --- | --- | --- |
| 0–1 min | Lire [la vidéo originale](Fontainebleau_original.mp4), puis le MP4 annoté produit par [le test vidéo](Fontainebleau_test_video.ipynb). | Repérer la ligne orange au sol et le panache au-dessus. Montrer un passage où la fumée reste visible alors que son cadre disparaît. |
| 1–2 min | Dans [le notebook météo](Fontainebleau_ERA5.ipynb), ouvrir la section 4 et faire défiler deux dates Copernicus. | Situer le départ du feu et distinguer l’heure du vent de la date des contours. |
| 2–3 min | Dans [la simulation](Fontainebleau_simulation_images.ipynb), exécuter les deux premières cellules de code, puis cliquer sur la carte de gauche. | Le bleu représente la prédiction du modèle. Cliquer sur **Lancer la simulation** pour voir la référence en orange. |
| 3–4 min | Garder le même départ et le même horizon. Comparer **Forêt humide** et **Forêt sèche**, puis changer uniquement la direction du vent. | Les deux scénarios prédéfinis modifient plusieurs paramètres. Le dernier essai permet d’isoler l’effet du vent. |
| 4–5 min | Dans **Modèle 1 · Analyser une photo**, exécuter la cellule puis cliquer sur **Tester l’exemple** ou **Importer**. | CLIP décrit une scène entière. YOLO encadre les objets et fournit leur position dans l’image. |

## 1. Détecter le feu et la fumée dans une vidéo

Dans [Fontainebleau_test_video.ipynb](Fontainebleau_test_video.ipynb), cliquer sur **Tout exécuter** puis sélectionner `Fontainebleau_original.mp4`. La dernière cellule affiche la vidéo annotée. Le panneau **Fichiers** contient aussi `Fontainebleau_annote.mp4` et `Fontainebleau_detections.csv`. Le CSV indique l’instant et le nombre de cadres de chaque classe pour chaque image analysée.

Le modèle part des poids génériques de YOLO11n. L’entraînement utilise 1 200 images de D-Fire, réparties entre apprentissage (840), validation (180) et test réservé (180). Le notebook de démonstration choisit les poids sur la validation. Il réutilise les poids dans la même session Colab. Une nouvelle session entraîne à nouveau le modèle, ce qui peut faire varier les résultats.

Le clip comprend 722 images en 720 × 1 280 à 30 images par seconde. OpenCV lit une image sur trois, soit dix observations par seconde. YOLO utilise une taille d’entrée de 416 pixels et un seuil de confiance de 0,25. Chaque image compte une seule fois par catégorie, même si plusieurs cadres apparaissent.

| Détections sur une même image | Images | Part des 241 images |
| --- | ---: | ---: |
| Feu seul | 117 | 48,5 % |
| Fumée seule | 26 | 10,8 % |
| Feu et fumée | 51 | 21,2 % |
| Aucune des deux classes | 47 | 19,5 % |
| **Total** | **241** | **100 %** |

Une détection apparaît donc sur **194 images sur 241**. Ce taux décrit la fréquence des prédictions. Pour calculer la précision et le rappel sur ce clip, il faudrait annoter manuellement les flammes et la fumée, puis comparer leurs emplacements aux cadres prédits.

Lors de l’entraînement local, sur les **180 images de validation D-Fire**, YOLO11n a obtenu une précision de **52,7 %**, un rappel de **57,8 %**, une mAP@50 de **55,2 %** et une mAP@50–95 de **28,6 %**. La baisse quand le critère de recouvrement devient plus strict montre la difficulté à tracer précisément les contours.

## 2. Relier la scène à la météo et aux observations satellites

Le point d’étude est situé près du Bois Rond, dans les Trois-Pignons, à 48,39° N et 2,56° E. La maille ERA5 la plus proche utilisée dans le projet est centrée sur 48,50° N et 2,50° E. Le **12 juillet 2026 à 18 h à Paris** correspond à 16 h UTC. C’est l’heure choisie pour l’étude météo. L’heure exacte de la prise de vue aérienne reste inconnue.

| Données consultées à 18 h | Température à 2 m | Humidité relative | Vent à 10 m | Direction vers laquelle souffle le vent |
| --- | ---: | ---: | ---: | ---: |
| ERA5 via Open-Meteo | 35,5 °C | 19 % | 21,2 km/h | 243° |
| Extrait NetCDF Copernicus | 36,0 °C | Non fournie dans l’extrait | 20,1 km/h | 246° |

Les deux lectures indiquent un vent dirigé vers l’ouest-sud-ouest. Cela donne une direction plausible de transport du panache. Le relief et les mouvements de l’air chaud peuvent dévier la fumée localement.

La section 4 superpose la végétation, les routes et les périmètres brûlés. La frise parcourt la période du 12 au 19 juillet et propose **cinq relevés Copernicus**. Entre deux observations, elle conserve le dernier contour connu. Les liens vers les caméras de l’A6 ouvrent les vues actuelles.

La section 5 illustre la création d’un compte rendu à partir d’une détection et d’une heure. Par défaut, `QUICK = True` utilise une détection fictive explicitement marquée comme exemple. Pour tester une image réelle, passer à `False`, puis fournir une photo et les poids `fontainebleau/fontainebleau_yolo11n.pt` récupérés dans la session vidéo.

## 3. Comparer une prédiction et une simulation de référence

Le terrain de calcul comporte 30 × 20 cellules. Un automate fait évoluer le feu par étapes selon le voisinage, le combustible, le vent et les paramètres du scénario. Une régression logistique apprend à reproduire cette évolution sur **360 scénarios générés**. Elle donne à chaque cellule un score pour les horizons de 1, 3 et 6 heures. Le seuil d’affichage est fixé à 0,45.

Sur **80 autres scénarios**, le recouvrement est mesuré par l’IoU, soit le nombre de cellules communes aux deux zones divisé par le nombre de cellules appartenant à au moins une des deux. Les cas où les deux zones sont vides sont exclus de la moyenne.

| Horizon simulé | IoU moyenne |
| --- | ---: |
| 1 heure | 31,7 % |
| 3 heures | 61,4 % |
| 6 heures | 67,0 % |

À court terme, quelques cellules de décalage peuvent représenter une grande part de la zone. La hausse de l’IoU indique un meilleur accord avec l’automate dans cette expérience. Les fonds IGN et les contours Copernicus sont géographiques. La grille de propagation utilise des distances abstraites et un relief simulé. Ces scores évaluent donc la reproduction de l’automate, sans valider une prévision opérationnelle à Fontainebleau.

## 4. Interpréter une photo

Le modèle CLIP quantifié compare la photo à des descriptions de feu de végétation, d’incendie de bâtiment, de véhicule en feu, de fumée, de vapeur, de brouillard ou de scène ordinaire. Une deuxième hypothèse apparaît lorsque l’écart entre les deux meilleures similarités est inférieur à **0,016**. Le premier lancement télécharge environ 150 Mo.

Sur la photo de forêt en flammes utilisée en démonstration, le modèle indique **feu de végétation**, **flammes visibles** et **intensité visuelle forte**. La couleur du panache reste incertaine. L’indicateur combine la similarité avec des descriptions de flammes et, dans certains cas proches, la proportion de zones orange lumineuses. L’exposition et le cadrage influencent donc ce résultat. Une mesure de puissance thermique exigerait d’autres données.

## Fichiers et provenance

| Notebook | Rôle |
| --- | --- |
| [Fontainebleau_test_video.ipynb](Fontainebleau_test_video.ipynb) | Application de YOLO11n à la vidéo de Fontainebleau et export des détections. |
| [Fontainebleau_ERA5.ipynb](Fontainebleau_ERA5.ipynb) | Adaptation météo, cartographie et chronologie du massif. |
| [Fontainebleau_simulation_images.ipynb](Fontainebleau_simulation_images.ipynb) | Démonstration principale de propagation et d’analyse photo. |
| [Demo_feu_Colab.ipynb](Demo_feu_Colab.ipynb) | Version antérieure de la carte et premières observations visuelles. |
| [fire_detection_yolo.ipynb](fire_detection_yolo.ipynb) | Support de cours sur D-Fire, YOLO, la vidéo et la webcam. Ses résultats intégrés concernent d’autres séquences. |
| [Forest_Fire_Detection_YOLO11_using_roboflow.ipynb](Forest_Fire_Detection_YOLO11_using_roboflow.ipynb) | Support de cours consacré aux images fixes. Le téléchargement des données requiert un accès Roboflow. |
| [05_era5_and_integration.ipynb](05_era5_and_integration.ipynb) | Support de cours d’origine sur la météo et la vision par ordinateur. |

## Bilan

Le détecteur retrouve une partie du front de flammes sur une vidéo réelle. Les écarts sur la fumée montrent pourquoi il faut aussi tester des scènes sans feu, de la brume et des panaches industriels. Pour évaluer la propagation réelle, il faudrait ensuite géolocaliser les détections et disposer de contours horodatés aux mêmes horizons que le modèle, sur plusieurs incendies indépendants.

### Sources

- [Vidéo de @rophilogene publiée par Free Dom le 13 juillet 2026](https://freedom.fr/incendie-spectaculaire-a-fontainebleau-des-centaines-dhectares-de-foret-detruits-video/) et [récit de l’incendie par l’ONF](https://www.onf.fr/onf/+/2d9c::fontainebleau-sous-les-flammes-incendie-mobilisation.html).
- [Notebooks du cours Efrei](https://github.com/rjlobosco/Efrei), [D-Fire](https://huggingface.co/datasets/badsaarow/d-fire), [Ultralytics YOLO](https://docs.ultralytics.com/) et [CLIP au format ONNX](https://huggingface.co/Xenova/clip-vit-base-patch32).
- [Copernicus EMSR894](https://mapping.emergency.copernicus.eu/activations/EMSR894/), [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) et [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api).
- [BD Forêt](https://www.data.gouv.fr/datasets/bd-foret-r), [BD TOPO](https://www.data.gouv.fr/datasets/bd-topo-r) et [MNT LiDAR HD de l’IGN](https://www.data.gouv.fr/datasets/mnt-lidar-hd).
