# Protocole de recherche : Fashion-MNIST en octets

> Version publiée : le nom de l'auteur et les heures d'horloge ont été remplacés par des repères relatifs. Le reste du texte est inchangé.
Version 1, écrite le 2026-12-29 AVANT toute expérience GPU. Tout écart est noté dans la section « Écarts ».

## Question et objectif
Quelle précision maximale atteint un programme Python/NumPy complet (code + import + poids) à budget d'octets fixé ?
- Objectif principal : 85 % en 400 octets ou moins.
- Objectifs secondaires : meilleure précision à <= 250 et <= 300 octets.
- Référence : programme v0, 256 octets, 82,72 % en test (83,37 % en validation).

## Règles du jeu
- Entrée X : image 28x28, float dans [0,1]. Sortie : p, la classe.
- Taille = longueur du fichier en octets, sans saut de ligne final. NumPy et Python ne comptent pas.
- Le score officiel est celui du fichier exécuté tel quel, jamais celui de l'optimiseur.

## Données : cinq rôles étanches
| Jeu | Taille | Usage |
|---|---|---|
| FIT-A | 40 000 (images 0-39 999 de la permutation, graine 0) | ajuster les octets |
| FIT-H | 10 000 (40 000-49 999) | trier les idées pendant l'évolution |
| SEL | 5 000 | choisir les finalistes |
| CONF | 5 000 | confirmer, une fois par finaliste, sans effet sur les choix |
| TEST | 10 000 officielles | une seule mesure par programme gelé, 3 programmes au plus |

Limites connues : la v0 a déjà utilisé SEL+CONF pour des choix et TEST une fois. La validation n'est donc pas totalement vierge.
Le code de recherche ne lit jamais les fichiers t10k ; la mesure finale est dans un script séparé.

## Hypothèses
- H1 : la formule octet -> poids limite plus la précision que les variables.
- H2 : une optimisation par relaxation continue puis descente discrète bat un départ aléatoire à temps égal.
- H3 : un alphabet avec caractères de contrôle (123 symboles contre 93) améliore la précision sans coût en octets.

## Phases
0. Contrôles : le moteur GPU doit reproduire la v0 à l'image près ; test d'étiquettes mélangées (doit donner ~10 %).
1. Ablations H1-H3 à variables fixes, même budget, plusieurs graines.
2. Évolution de programmes (canaux, non-linéarité, transformée, découpe, formule de poids), en niches de taille <=250, <=300, <=400.
   Aptitude = moyenne des 4 meilleures répliques sur FIT-H (moins sensible à la chance qu'un maximum).
3. Réévaluation des meilleurs candidats avec de nouvelles graines, sur FIT-A+FIT-H, choix sur SEL. Corrige l'effet « gagnant chanceux ».
4. Recherche longue (population + perturbations) sur un finaliste par niche.
5. Gel (SHA-256), CONF, puis TEST une fois. Intervalle de Wilson à 95 % et test de McNemar contre la v0.

## Règles de décision
- H2/H3 retenues si l'écart moyen dépasse 2 erreurs types.
- On publie aussi les échecs : chaque essai est écrit dans runs/log.jsonl.
- Arrêt : 2 heures de calcul, quel que soit le résultat.
- Aucun réglage après lecture du TEST. Une nouvelle version exigerait un nouveau protocole.

## Reproductibilité
Graines fixées, code et journal conservés, vérification finale par un script indépendant sur deux versions de NumPy.

## Écarts
- Juste avant le lancement : repetition generale de 5 min (runs/repetition/) pour tester le code. Elle a lu SEL ; ses programmes et ses choix ne sont pas repris.
- La phase 2 utilise 20 000 images de FIT-A, pour la vitesse.
- Le TEST est limite a 3 programmes : un par niche de taille.
- 19 min après le lancement, TEST v1 non lu : l'auteur fixe le seuil de publication à 85 % au TEST en 300 octets ou moins (niches 250 et 300).
- 19 min après le lancement : les programmes finaux pourront être raccourcis par réécriture équivalente (`[*b"..."]**c_[a:b]`, `argmax(...)`) avant le gel, seulement si les prédictions sont identiques sur SEL+CONF. Aucun poids n'est changé.
- Après publication : `fashion269.py` et `fashion374.py` sont des réécritures de `fashion275.py` et `fashion380.py` sans le facteur d'échelle (`*4`, `*9`), inutile avant une racine cubique. Aucun poids n'est changé. Les prédictions sont identiques sur les 10 000 images du TEST ; ses étiquettes n'ont pas été relues.
