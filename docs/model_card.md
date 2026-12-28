# Fiche du modèle

**Réalisé par Nada Helali ([nadahelali2](https://github.com/nadahelali2)) et Aymane Salkhi ([aymanesalkhi1](https://github.com/aymanesalkhi1))**

## Tâche

Génération conditionnelle de radiographies thoraciques 64 × 64, classe = normal ou pneumonie.

## Modèles

| Modèle | Rôle | Conditionnement |
|---|---|---|
| Classifieur CNN | Référence, FID, utilité, TSTR | — |
| CVAE | Baseline générative | classe + espace latent |
| GAN conditionnel | Second générateur | classe + bruit |

## Données

PneumoniaMNIST officiel, 64 × 64, train / val / test = 4 708 / 524 / 624.

## Entraînement

Voir `configs/default.yaml`. Graine 42. Les images synthétiques ne sont jamais ajoutées à la validation ni au test.

## Évaluation

- FID dans l’espace de caractéristiques du classifieur
- Respect de la classe via le classifieur réel
- Utilité : train réel + normales synthétiques, test réel
- TSTR : train uniquement synthétique, test réel
- Mémorisation : corrélation au plus proche voisin du train

## Limites

Résolution faible, une seule modalité, pas d’avis médical, CPU local possible mais plus lent qu’un GPU Colab.

## Avertissement

Sorties synthétiques, non diagnostiques.
