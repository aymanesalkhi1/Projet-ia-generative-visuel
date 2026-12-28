# Réflexion éthique

**Réalisé par Nada Helali ([nadahelali2](https://github.com/nadahelali2)) et Aymane Salkhi ([aymanesalkhi1](https://github.com/aymanesalkhi1))**

## Finalité

Le projet étudie si des images médicales synthétiques, contrôlées par une classe, peuvent aider un classifieur. Il ne construit pas un outil de diagnostic.

## Confidentialité

Le jeu utilisé est public et déjà préparé pour la recherche. Aucune donnée patient locale n’est collectée. Un modèle génératif peut malgré tout mémoriser des exemples d’entraînement : le protocole compare donc chaque image générée à son plus proche voisin dans le train.

## Usage interdit

Une radio synthétique réaliste pourrait être prise pour un vrai examen. La démo tamponne chaque image **SYNTHETIQUE — NON DIAGNOSTIQUE**. Ces images ne doivent pas entrer dans un dossier médical, ni servir à tromper un clinicien ou un système d’assurance.

## Biais

Le modèle ne voit que des radios d’enfants, une seule source, et une résolution 64 × 64. Il ne représente ni les adultes, ni d’autres hôpitaux, ni d’autres appareils.

## Classe rare

Le train est déséquilibré : les radios normales sont minoritaires. L’évaluation mesure donc séparément le rappel de la classe normale, et les images synthétiques ne sont ajoutées qu’à l’entraînement.

## Limite scientifique

Un gain éventuel sur ce petit jeu ne prouverait pas une utilité clinique. Une validation par un radiologue resterait indispensable avant tout usage pédagogique réel.
