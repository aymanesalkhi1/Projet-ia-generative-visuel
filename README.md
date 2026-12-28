# Projet 2 — Images médicales synthétiques

**Réalisé par Nada Helali ([nadahelali2](https://github.com/nadahelali2)) et Aymane Salkhi ([aymanesalkhi1](https://github.com/aymanesalkhi1))**

Générer des radiographies thoraciques **contrôlées par la classe** (normal ou pneumonie), comparer un **CVAE** et un **GAN conditionnel**, puis tester si les images synthétiques aident un classifieur, surtout sur la classe rare.

Ce dépôt suit le guide étudiant *Projets d’IA générative visuelle*, projet 2.

## Résultats principaux

Entraînement CPU, graine 42. Détail dans `results/metrics.json` et `report/Rapport_finaliser.pdf`.

| Mesure | CVAE | cGAN |
|---|---:|---:|
| FID (plus bas = mieux) | 185,3 | 48,2 |
| Classe reconnue | 64,3 % | 94,7 % |
| Rappel normal après ajout au train | 0,538 | 0,346 |
| Copie au-dessus du seuil réel | 1,12 % | 0,00 % |

Référence réelle : accuracy 0,859, rappel de la classe normale 0,637. L’ajout d’images synthétiques n’améliore pas la classe rare sur ce protocole.

Les images produites ne doivent jamais servir au diagnostic d’un patient.

## Installation

```bash
python -m pip install -r requirements.txt
python data/download.py
```

Le guide impose un GPU de 12 Go maximum. Le code tourne aussi sur CPU, plus lentement.

## Lancer les expériences

```bash
python scripts/run_pipeline.py
```

Essai rapide :

```bash
python scripts/run_pipeline.py --quick
```

Les poids vont dans `checkpoints/`. Les figures et `metrics.json` vont dans `results/`.

## Démo

```bash
python demo/app.py
```

Choisir CVAE ou cGAN, la classe, puis générer. Chaque film porte le tampon synthétique.

La vidéo de démonstration est dans `demo/demo.mp4`.

## Organisation

| Dossier | Contenu |
|---|---|
| `README.md` | Présentation, installation, lancement et résultats principaux |
| `notebooks/` | 01 données, 02 CVAE, 03 cGAN, 04 évaluation, 05 démo |
| `src/` | Code réutilisable |
| `configs/` | Hyperparamètres |
| `data/` | Script de téléchargement et fiche des données, sans données lourdes |
| `results/` | Figures, tableaux et exemples générés |
| `demo/` | Application Gradio et courte vidéo |
| `report/` | Rapport final |
| `docs/` | Licences, fiche du modèle et réflexion éthique |

Les données `.npz` et les poids `.pt` ne sont pas déposés dans Git.
