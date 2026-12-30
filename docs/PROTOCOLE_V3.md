# Protocole version 3 (écrit le 2026-12-30, avant toute expérience de cette version)

## Questions
- **A. Plus petit.** Un programme de 255 octets ou moins peut-il égaler `fashion269.py` (86,07 % au TEST) ? Piste : 251 caractères Latin-1 au lieu de 123, exposants 13 à 22.
- **B. Plus de marge à 1 ko.** Un programme de 1 024 octets ou moins peut-il dépasser `fashion995.py` (90,10 % au TEST) ? Piste : des contours séparés par orientation. Cible : 90,5 %.

## Ce qui est déjà connu
Des essais courts sur processeur ont précédé ce protocole (graines peu nombreuses). Ils ont utilisé FIT-H pour trier, puis les 10 000 images de SEL et CONF pour regarder six programmes (235, 255 et 260 octets). SEL et CONF des versions 1 et 2 ne sont donc plus neutres. Aucune étiquette du TEST n'a servi.

## Rôles des données (permutation des versions 1 et 2, graine 0)
| Rôle | Images | Usage |
|---|---|---|
| Entraînement | 0 à 29 999 et 40 000 à 49 999 | exploration (30 000 ou 40 000 images) |
| TRI3 | 50 000 à 59 999 | tri des essais ; rejoint l'entraînement des finalistes |
| SEL3 | 30 000 à 34 999 | choix entre finalistes |
| CONF3 | 35 000 à 39 999 | une seule lecture, programmes gelés |
| TEST | les 10 000 images officielles | une seule lecture, quatrième au total |

SEL3 et CONF3 n'ont servi qu'à l'entraînement dans les versions précédentes, jamais à un choix. Les programmes de la version 3 ne sont jamais entraînés dessus. Les programmes publiés, eux, l'ont été : le témoin est donc leur recette, réentraînée dans les mêmes conditions.

## Plan (budget : environ 2 h de GPU)
1. Exploration A, puis B : combinaisons de cartes fixes, découpes, plages d'exposants. Tri sur TRI3.
2. Hypothèses testées sur la meilleure recette de chaque volet, graines appariées. Un changement est retenu si son gain moyen dépasse 2 erreurs types :
   - H1 : images d'entraînement décalées d'un pixel ;
   - H2 : étiquettes adoucies par un réseau professeur, qui n'a jamais vu l'image qu'il étiquette ;
   - H3 : transformée sur tous les axes ou sur deux axes ;
   - H4 : plage d'exposants.
3. Finalistes : trois recettes et le témoin par volet, nouvelles graines, 50 000 images, choix sur SEL3.
4. Recherche longue sur le gagnant de chaque volet. Le témoin A reçoit le même temps que le gagnant A.
5. Gel des fichiers et de leurs empreintes, puis lecture unique de CONF3.

## Barrière avant le TEST
- A : lu si son score sur CONF3 n'est pas inférieur de plus de 0,5 point à celui du témoin A.
- B : lu si son score sur CONF3 dépasse celui du témoin B.
- Un volet qui échoue à sa barrière n'est pas lu au TEST, et son échec est publié.

## Critères de succès au TEST
- A : au moins 86,07 % en 255 octets ou moins.
- B : plus de 90,10 % en 1 024 octets ou moins. La cible de 90,5 % est un objectif, pas un critère.
- Écarts appariés avec `fashion269.py` et `fashion995.py`, test de McNemar et intervalles à 95 %. Aucun réglage après la lecture.

## Vérification
Les fichiers réels sont exécutés tels quels, image par image, par un script séparé, avec deux versions de NumPy.

## Écarts
- Avant le lancement : une répétition miniature (400 images d'entraînement) a lu SEL3 une fois. Ses programmes ne sont pas repris et ses scores n'ont servi à aucun choix. Le code a ensuite été corrigé pour qu'une répétition ne lise plus SEL3.
- Avant le lancement : si une hypothèse est retenue, la meilleure recette reste aussi candidate sans aucun changement, soit quatre recettes et le témoin.
- Première exécution arrêtée après environ 12 minutes, pendant l'exploration A. Le calcul rapide des cartes utilisait une transformée sur deux axes, alors que les programmes la font sur trois. Mesure sur processeur : 84,2 % contre 85,6 % à recette égale (255 octets, 2 graines). Seul TRI3 avait été lu. Le calcul rapide reproduit maintenant les vrais programmes (150 recettes au hasard sur 150), et l'exploration repart de zéro. L'hypothèse H3 est donc tranchée avant le lancement : transformée sur tous les axes.
- L'ordre des cartes compte avec cette transformée : l'exploration peut maintenant le changer.
- Essai sur processeur : garder aussi les fréquences négatives n'apporte rien à 261 octets ou moins (11 découpes, 2 graines). Non retenu.

## Résultats
| Programme | SEL3 | CONF3 | TEST | Référence au TEST | Écart apparié (IC à 95 %) |
|---|---|---|---|---|---|
| `fashion248.py` (A) | 86,34 % | 86,36 % | 85,83 % | 86,07 % (269 octets) | −0,24 (−0,84 à +0,36) |
| `fashion1009.py` (B) | 91,50 % | 91,38 % | **90,48 %** | 90,10 % (995 octets) | +0,38 (−0,08 à +0,84) |

- **A : échec au critère** (86,07 % requis). L'écart n'est pas concluant (McNemar p = 0,46).
- **B : succès au critère** (plus de 90,10 %). La cible de 90,5 % est manquée de 2 images, et l'écart apparié n'est pas concluant à lui seul (McNemar p = 0,12). Contre la même recette réentraînée, sur CONF3 : +0,78 (IC 0,18 à 1,38 ; p = 0,013).
- Barrières : A à −0,14 point du témoin sur CONF3, B à +0,78. Les deux volets ont été lus au TEST. Lectures du TEST au total : 4.
- H1 (décalages) et H2 (professeur) : aucun gain retenu. H4 : aucun gain retenu.
- Piste des contours par orientation : absente des huit meilleures recettes de B.
- La recherche longue n'a rien amélioré pour B.
- Ces programmes demandent NumPy 2 ou plus récent, à cause de `abs`. Prédictions identiques avec NumPy 2.3.5 et 2.5.3.
