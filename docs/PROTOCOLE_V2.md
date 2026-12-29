# Protocole version 2 (écrit le 2026-12-29, avant lecture du TEST de la version 1)

> Version publiée : le nom de l'auteur et les heures d'horloge ont été remplacés par des repères relatifs. Le reste du texte est inchangé.

## Objectifs
- Publication : >= 85 % au TEST en <= 300 octets (seuil fixé par l'auteur).
- Ambitieux : >= 90 % au TEST en <= 1 024 octets. Un échec sera publié comme tel.
- Courbe précision/taille à 250, 300, 400 et 1 024 octets.

## Hypothèses, chacune testée seule contre la version 1, à octets égaux, 5 graines appariées
| Id | Changement | Coût en code |
|---|---|---|
| A1 | Réécriture équivalente du code, octets réinvestis en poids | -7 ou plus |
| A2 | Deux octets additionnés par variable (quantification additive), avec moitié moins de variables | quelques octets |
| A3 | Finition par une perte proche de l'erreur 0-1 (alpha-perte) | 0 |
| A4 | Descente par paires d'octets après la descente simple | 0 |
| A5 | Petit réseau convolutif à poids ternaires, 600 à 1 024 octets | à mesurer |

## Décision
- Un changement est retenu si son gain moyen apparié sur FIT-H dépasse 2 erreurs types.
- Les changements retenus sont ensuite combinés, puis l'ensemble est réévalué avec de nouvelles graines.
- Mêmes rôles de données que la version 1. SEL et CONF ont déjà servi : ce sera écrit dans le rapport.

## TEST
- Une seule lecture supplémentaire, sur 4 programmes gelés au plus.
- Le rapport indiquera le nombre total de lectures du TEST depuis le début (v0, v1, v2).

## Arrêt
Budget de calcul fixé par l'auteur avant le lancement.

## Volet 1 ko (ajout du 2026-12-29, après la version 1, avant toute expérience de ce volet)
- Budget de calcul : environ 3 h de GPU, arrêt possible avec le fichier STOP.
- Fichier <= 1 024 octets, ligne d'encodage comprise. Témoin : la recette linéaire de la version 1 agrandie à 1 ko.
- Exploration : entraînement sur FIT-A (40 000), tri sur FIT-H. Le réseau professeur de cette étape ne voit que FIT-A.
- Finalistes : nouvelles graines, entraînement sur FIT-A+FIT-H, choix sur SEL, confirmation unique sur CONF.
- TEST : une seule lecture, sur un programme gelé (deux au plus, dont le témoin). Ce sera la troisième lecture du TEST au total.
- Succès si >= 90 % au TEST. Sinon, le résultat est publié tel quel.
- Écart, après environ 45 min d'essais pilotes : le réseau ternaire (environ 85 % en FIT-H, entraînement court) et le réseau à poids en puissances (84 % au mieux) sont abandonnés après les essais pilotes. Nouvelle piste : recette linéaire, avec plus de cartes fixes (gradient du gradient, décalages, tris). Seul FIT-H a servi à ce choix. Témoin linéaire agrandi : environ 86,5 % sur FIT-H.
- Écart : une répétition générale de quelques minutes a lu SEL une fois. Son programme n'est pas repris, et ses résultats n'ont servi à aucun choix.
- Écart : les hypothèses A2, A3 et A4 n'ont eu que des essais exploratoires à 2 graines, sans gain convaincant. Elles n'ont pas été testées selon le plan.
- L'évolution a porté sur 147 programmes, suivie de 6 finalistes et d'une recherche longue de 42 minutes.

## Résultat du volet 1 ko
- Programme gelé : 995 octets. SEL : 89,66 %. CONF : 90,24 %. **TEST : 90,10 %** (intervalle à 95 % : 89,5 à 90,7 %). Objectif atteint.
- Lectures du TEST au total : 3 (v0, version 1, volet 1 ko).
