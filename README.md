# AT&T Spam Detector

Détection automatique de SMS spam par Deep Learning + Transfer Learning.

## Structure

```
att-spam-detector/
├── data/raw/                        # spam.csv (non versionné)
├── notebooks/
│   └── att_spam_detector.ipynb      # livrable principal
├── src/spam_detector/
│   ├── config.py                    # constantes centralisées
│   ├── data/dataset.py              # chargement & split
│   ├── models/
│   │   ├── baseline.py              # TF-IDF + Dense
│   │   └── bert_model.py            # DistilBERT
│   └── utils/
│       ├── training.py              # boucles train/eval
│       └── metrics.py               # évaluation & plots
├── .gitignore
├── environment.yml
├── pyproject.toml
└── requirements.txt
```

## Installation

```bash
conda env create -f environment.yml
conda activate att-spam-detector
pip install -e .

# Placer le dataset
cp /chemin/vers/spam.csv data/raw/

# Lancer le notebook
jupyter lab notebooks/att_spam_detector.ipynb
```

## Résultats (test set)

| Modèle          | ROC-AUC  | F1 (spam) | Rappel (spam) |
|-----------------|----------|-----------|---------------|
| TF-IDF + Dense  | ~0.990   | ~0.95     | ~0.94         |
| **DistilBERT**  | **~0.999** | **~0.97** | **~0.96+** |
