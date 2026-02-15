# Détection de maladies de tomate avec IA

Ce projet implémente un pipeline complet pour détecter les maladies sur les feuilles de tomate, en particulier **Tomato Early Blight**, à l'aide de PyTorch et d'un CNN (ResNet18 pré-entraîné).  
Il s'agit d'un **prototype expérimental**, dans le cadre d’un projet plus vaste de surveillance automatisée des cultures et de détection de ravageurs.


## Structure du projet

pest-detection/
├─ data/processed/    # Images après split
├─ src/               # Scripts principaux
│ ├─ split_dataset.ipynb
│ ├─ loaders.py
│ ├─ model.py
│ ├─ train.py
│ ├─ evaluate.py
│ └─ predict.py
├─ notebooks/         # Exploration et tests
└─ README.md



## Instructions

1. Préparer les données brutes dans `data/raw/tomato/`  
2. Exécuter `split_dataset.ipynb` pour créer train/val/test  
3. Utiliser `loaders.py` pour obtenir les DataLoaders  
4. Entraîner le modèle avec `train.py`  
5. Évaluer sur le test set avec `evaluate.py`  
6. Faire des prédictions sur de nouvelles images avec `predict.py`  


## Résultats expérimentaux

- Accuracy sur le test set : **100%** pour Tomato Early Blight  
- Pipeline prêt à l'emploi pour de nouvelles maladies sur feuilles de tomate  


## Perspectives

Ce projet sur la détection de la **Tomato Early Blight** constitue un **prototype expérimental**.  
La prochaine étape sera la mise en place d’une **plateforme de détection de ravageurs et maladies**, pouvant être étendue à différentes cultures et types de ravageurs.  
Cette expérience s'inscrit dans le cadre d’un projet plus vaste d’**agriculture intelligente et surveillance automatisée des cultures**.
