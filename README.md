# Prédiction de tags Stack Overflow — TF-IDF vs BERT

Projet du cours **From PoC to Prod** (EPF 5A).

À partir du **titre** d'une question Stack Overflow, on prédit automatiquement ses **tags** (`python`, `c#`, `sql`…). Une question peut avoir plusieurs tags : c'est de la **classification multi-label**.

Deux approches sont comparées sur **le même découpage des données** :

1. **Data Science classique** : TF-IDF (mots + n-grammes de caractères) + régression logistique *One-vs-Rest*.
2. **Deep Learning** : fine-tuning de **BERT** (`bert-base-uncased`).

## Données

`data/stackoverflow_posts.csv` contient une ligne par couple (question, tag).

| | |
|---|---|
| Questions | 4 609 |
| Tags différents | 681 |
| Tags par question | 2,2 en moyenne (1 à 5) |
| Longueur des titres | ~8 mots |

**Préparation** (`src/preprocessing.py`) :

- regroupement par question ;
- conservation des tags vus **au moins 20 fois**, soit 86 tags couvrant 89 % des questions ;
- découpage **stratifié multi-label** en 70 / 15 / 15 (train / validation / test), avec `seed=42`.

## Résultats (jeu de test, 611 questions)

| Métrique | TF-IDF + LogReg | BERT fine-tuné |
|---|---|---|
| **F1 micro** | **0.561** | **0.562** |
| F1 macro | **0.512** | 0.494 |
| Précision (micro) | **0.616** | 0.605 |
| Rappel (micro) | 0.516 | **0.524** |
| Précision@1 | 0.655 | **0.676** |
| Temps d'entraînement | **8 s (CPU)** | 334 s (GPU T4) |
| Temps de prédiction | **0.2 ms / question (CPU)** | 0.9 ms / question (GPU) |
| Taille du modèle | **13.5 Mo** | 438 Mo |

![Comparaison des deux modèles](results/comparison.png)

### Conclusion

- **Qualité équivalente.** Les deux modèles ont le même F1 micro (0.56).
  - BERT est légèrement meilleur sur le premier tag proposé (précision@1).
  - TF-IDF est légèrement meilleur sur les tags rares (F1 macro).
- **Coût très différent.** Par rapport à TF-IDF, BERT est environ 40× plus long à entraîner et 32× plus lourd. Il lui faut aussi un GPU.
- **Pourquoi BERT ne fait pas mieux.**
  - Les titres sont très courts (~8 mots) et le tag y est souvent écrit en toutes lettres : la détection de mots-clés suffit.
  - Les données sont peu nombreuses (2 866 titres d'entraînement).
  - Le tokenizer de BERT découpe mal le vocabulaire technique (`c#` devient `c` + `#`).
- **Recommandation pour la production : le modèle TF-IDF.** Il est léger, rapide, fonctionne sans GPU et reste interprétable.
- **Quand BERT pourrait valoir la peine.** Avec plus de contexte : le corps des questions, plus de données, ou un modèle pré-entraîné sur du code (CodeBERT).

**Itération sur BERT.** Un premier entraînement donnait F1 micro = 0.48 et F1 macro = 0.23. Le diagnostic a montré trois problèmes : le modèle restait bloqué à prédire « aucun tag », il était sous-entraîné, et il ignorait les tags rares. Les corrections ont fait passer les scores à 0.56 et 0.49 :

- ajout de `pos_weight` ;
- learning rate plus élevé ;
- plus d'epochs ;
- batch plus petit.

Le détail est dans le notebook 02.

Les résultats détaillés sont dans [results/](results/) et l'analyse dans les notebooks.

### Optimisations mises en place

- **Seuil de décision** optimisé sur la validation, au lieu de 0,5. Au moins un tag est toujours prédit.
- **TF-IDF** :
  - combinaison mots (1–2 grammes) et caractères (2–5 grammes) ;
  - nettoyage qui préserve `c#`, `c++`, `.net` ;
  - `class_weight="balanced"` ;
  - choix de `C` sur la validation.
  - Variantes testées et écartées : SVM linéaire, régression logistique sans rééquilibrage.
- **BERT** :
  - `pos_weight` dans la perte pour rééquilibrer les tags rares ;
  - deux learning rates (5e-5 pour BERT, 1e-3 pour la couche de sortie) ;
  - batch de 16, jusqu'à 25 epochs ;
  - warmup puis décroissance linéaire ;
  - précision mixte fp16 ;
  - gradient clipping ;
  - early stopping sur le F1 de validation ;
  - `max_length=48`, adapté aux titres courts.

## Structure du projet

```
├── data/stackoverflow_posts.csv
├── notebooks/
│   ├── 01_exploration_tfidf.ipynb   # exploration + modèle TF-IDF (exécutable en local)
│   └── 02_bert_finetuning.ipynb     # fine-tuning BERT + comparaison (Google Colab, GPU)
├── src/
│   ├── preprocessing.py   # chargement, filtrage des tags, découpage stratifié
│   ├── metrics.py         # métriques et optimisation du seuil (communs aux 2 modèles)
│   ├── tfidf_model.py     # entraînement du modèle TF-IDF
│   ├── bert_model.py      # entraînement et prédiction BERT
│   └── predict.py         # prédiction en ligne de commande (TF-IDF)
├── tests/test_pipeline.py # tests automatiques (pytest)
├── results/               # métriques au format JSON / CSV, graphique de comparaison
└── requirements.txt
```

## Utilisation

```bash
pip install -r requirements.txt

python -m src.tfidf_model                                 # entraîne le modèle TF-IDF
python -m src.predict "How to center a div with CSS?"     # -> [('css', 0.993), ('html', 0.909), ...]
python -m pytest                                          # lance les tests
```

**BERT** : ouvrir `notebooks/02_bert_finetuning.ipynb` dans Google Colab, activer le GPU (*Exécution → Modifier le type d'exécution → T4 GPU*), renseigner l'URL du repo dans la 1ʳᵉ cellule, puis *Tout exécuter*.
