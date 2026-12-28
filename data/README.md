# Fiche des données

**Réalisé par Nada Helali ([nadahelali2](https://github.com/nadahelali2)) et Aymane Salkhi ([aymanesalkhi1](https://github.com/aymanesalkhi1))**

- **Jeu** : PneumoniaMNIST, collection MedMNIST v2 / MedMNIST+
- **Modalité** : radiographie thoracique pédiatrique, niveaux de gris
- **Taille utilisée** : 64 × 64 (le guide autorise 64 × 64 ou 128 × 128)
- **Tâche** : classification binaire normal (0) / pneumonie (1)
- **Découpage officiel** : train 4 708 · validation 524 · test 624
- **Licence** : CC BY 4.0
- **Source** : https://medmnist.com/ et https://zenodo.org/records/10519652
- **Téléchargement** : `python data/download.py`

Les images lourdes ne sont pas versionnées dans Git. Seul le script de téléchargement et cette fiche sont conservés.

## Déséquilibre du train

Dans le découpage officiel, le train contient davantage de pneumonies que de radios normales. La classe **normale** est donc la classe rare à suivre séparément, conformément au guide.

## Règle d’usage des images synthétiques

Les images générées ne sont ajoutées **qu’au jeu d’entraînement**. Validation et test restent entièrement réels.
