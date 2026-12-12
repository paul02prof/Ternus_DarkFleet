# Dark Fleet : note de méthode (équipe Ternus), envoi final L30

Fichier final : `searel6_P3_L30_rs090_f732f02b.csv`, score public 0,4026, sha1 f732f02b84d39062c2206a6c026074f1a9b40da8. Seules les données fournies ont été utilisées, sans donnée externe ni étiquetage manuel.

## Problème
Classer 15 000 navires du test en 18 comportements à partir de leurs pings AIS et de tables annexes (zones protégées, licences, registre, escales). Métrique : macro-F1. Le train (25 000 navires étiquetés) vient d'une mer (mer d'Arabie), le test et les 25 000 navires non étiquetés d'une autre (golfe du Bengale).

## Le décalage entre les deux mers et comment il est traité
Beaucoup de features brutes (vitesses, distance à la côte, profondeur, trous de signal, densité de rencontres) ont une distribution différente d'une mer à l'autre, et un classifieur adversarial reconnaît la mer presque parfaitement. Traitement :
1. Mises à l'échelle simples (longueurs et tonnages, vitesses en route) et retrait des features de couverture et de densité de rencontres.
2. **Rangs relatifs à la mer** : les 26 features les plus décalées (test d'AUC univariée train contre golfe) sont remplacées par leur rang centile calculé à l'intérieur de chaque mer, par type de navire quand le groupe est assez grand.
3. **Élagage adversarial** : un classifieur léger (train contre golfe) retire par paquets de 3 les features qui trahissent le plus la mer, jusqu'à 10 au maximum.
4. **Rangs spatiaux locaux et densité** (modèles srL) : rang de chaque feature clé parmi les 100 voisins géographiques les plus proches de la même mer (BallTree haversine sur la latitude et la longitude médianes), nombre de navires du même type à moins de 10 et 50 km et distance au navire d'un autre type le plus proche, ces comptes étant eux-mêmes convertis en rangs dans la mer.

## Modèles
- Base : validation croisée à 5 folds groupée par armateur, retrait des étiquettes suspectes, empilement avec le navire partenaire des rencontres, pseudo-étiquettes des navires non étiquetés (voir `upstream_code/pipeline_searel.py`).
- swapP3 : v22 brut (LightGBM) + srP_v23, srP_v16, srP_v38 (ExtraTrees réentraînés avec les rangs par mer et l'élagage adversarial), poids égaux.
- Modèles locaux : srL_v23 et srL_v16 (srP plus rangs locaux et densité). srL_v38 n'a pas été utilisé (arrêté faute de temps).
- Mélange : 0,7 x swapP3 + 0,3 x moyenne(srL_v23, srL_v16), sur les probabilités.

## Post-traitement (identique à rs090x)
Poids par classe (tableau fixe `w_v47_A.npy`), longlining x0,870, recalage des parts de classes prédites sur celles d'une soumission de référence B avec research_survey à 9,0 pour cent, puis surcharge mpa_fishing quand le détecteur spécialisé dépasse 0,40.

## Validation
CV groupée par armateur (macro-F1) et CV pondérée (poids adversarial au carré, pour ressembler à la mer du test). Le bruit de graine est d'environ 0,002, donc la CV pondérée sert à classer les modèles, pas à régler finement.

| Fichier | CV | CV pondérée | Public |
|---|---|---|---|
| rs090x | 0,3894 | 0,5265 | 0,4021 |
| L30 (final) | 0,3857 | 0,5212 | 0,4026 |

Le gain de L30 sur rs090x est de 0,0005 en public, ce qui est dans le bruit ; la CV pondérée préférait rs090x. Nous avons choisi L30 d'après le score public, en gardant rs090x comme solution de repli.

## Progression du score public (extraits)
B (v47 avec longlining x0,87 et override mpa) 0,3985, swapP3_sm 0,4009, rs085 0,4016, rs090x 0,4021, L30 0,4026. Le plus gros gain vient du traitement du décalage entre mers (rangs relatifs à la mer), puis du recalage des parts de classes.

## Ce qui n'a pas marché
Réglage fin des biais par classe (bias11half 0,4013, bias11 complet non envoyé), swapL avec les seuls modèles locaux (0,3994), lissage par k plus proches voisins des probabilités, graines supplémentaires, srP_v22, hybrides avec v22 brut, grille de poids (poids égaux déjà les meilleurs), mélanges à moitié avec B, research_survey à 9,5 ou 10 pour cent (0,4016 pour 9,5), ajustements de B (rs x1,05, trawling x1,07, 5e modèle), alignement CORAL ou par quantiles, pseudo-labels supplémentaires, décalage de prior, règle going_dark, BBSE et EM, CNN, recherche d'artefacts, proportions du monde réel.

## Reproductibilité
Le notebook `Ternus_DarkFleet_L30.ipynb` refait le mélange et le post-traitement depuis les sorties de modèles sauvegardées et retrouve le fichier à l'octet près (sha1 ci-dessus). Les entraînements complets depuis les données brutes n'ont pas été relancés pour cette livraison (plusieurs heures) : les scripts sont fournis dans `upstream_code/` tels qu'utilisés, avec les chemins absolus de notre poste.
