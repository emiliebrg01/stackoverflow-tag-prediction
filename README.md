# Stack Overflow tag prediction — TF-IDF vs BERT

**From PoC to Prod** course project (EPF, 5th year).

Given the **title** of a Stack Overflow question, we automatically predict its **tags** (`python`, `c#`, `sql`…). A question can have several tags: this is **multi-label classification**.

Two approaches are compared on **the same data split**:

1. **Classic Data Science**: TF-IDF (words + character n-grams) + *One-vs-Rest* logistic regression.
2. **Deep Learning**: fine-tuning **BERT** (`bert-base-uncased`).

## Data

`data/stackoverflow_posts.csv` has one row per (question, tag) pair.

| | |
|---|---|
| Questions | 4,609 |
| Distinct tags | 681 |
| Tags per question | 2.2 on average (1 to 5) |
| Title length | ~8 words |

**Preparation** (`src/preprocessing.py`):

- grouping by question;
- keeping tags seen **at least 20 times**: 86 tags covering 89% of questions;
- **multi-label stratified** 70 / 15 / 15 split (train / validation / test), with `seed=42`.

## Results (test set, 611 questions)

| Metric | TF-IDF + LogReg | Fine-tuned BERT |
|---|---|---|
| **Micro F1** | **0.561** | **0.562** |
| Macro F1 | **0.512** | 0.494 |
| Precision (micro) | **0.616** | 0.605 |
| Recall (micro) | 0.516 | **0.524** |
| Precision@1 | 0.655 | **0.676** |
| Training time | **8 s (CPU)** | 334 s (T4 GPU) |
| Prediction time | **0.2 ms / question (CPU)** | 0.9 ms / question (GPU) |
| Model size | **13.5 MB** | 438 MB |

![Comparison of the two models](results/comparison.png)

### Conclusion

- **Same quality** (micro F1 of 0.56 for both). BERT is slightly better on the top predicted tag, TF-IDF on rare tags.
- **Very different cost**: BERT takes ~40× longer to train, is ~32× larger and needs a GPU.
- **Why BERT doesn't do better**:
  - titles are short (~8 words) and often contain the tag itself, so keywords are enough;
  - there is little data (2,866 titles);
  - the tokenizer splits technical vocabulary poorly (`c#` → `c` + `#`).
- **Production recommendation: TF-IDF** (lightweight, fast, no GPU, interpretable).
- **When BERT could pay off**: with more context (question bodies, more data, a model pre-trained on code such as CodeBERT).

**BERT iteration.** The first run gave micro F1 = 0.48 and macro F1 = 0.23: the model was stuck on "no tag", undertrained and ignored rare tags. After adding `pos_weight`, a higher learning rate, more epochs and a smaller batch, it reaches 0.56 and 0.49. Details in notebook 02.

### Optimizations

- **Both models**: decision threshold tuned on validation (instead of 0.5), at least one tag predicted per question.
- **TF-IDF**:
  - word (1–2) and character (2–5) n-grams;
  - cleaning that preserves `c#`, `c++` and `.net`;
  - `class_weight="balanced"`;
  - `C` chosen on validation.
  - Discarded variants: linear SVM, and logistic regression without rebalancing.
- **BERT**:
  - `pos_weight`;
  - separate learning rates (5e-5 for the body, 1e-3 for the output layer);
  - warmup then linear decay;
  - fp16 and gradient clipping;
  - early stopping;
  - `max_length=48`.

## Project structure

```
├── data/stackoverflow_posts.csv
├── notebooks/
│   ├── 01_exploration_tfidf.ipynb   # exploration + TF-IDF model (runs locally)
│   └── 02_bert_finetuning.ipynb     # BERT fine-tuning + comparison (Google Colab, GPU)
├── src/
│   ├── preprocessing.py   # loading, tag filtering, stratified split
│   ├── metrics.py         # metrics and threshold tuning (shared by both models)
│   ├── tfidf_model.py     # TF-IDF model training
│   ├── bert_model.py      # BERT training and prediction
│   ├── ensemble.py        # weighted average of both models (weight tuned on validation)
│   └── predict.py         # command-line prediction (TF-IDF)
├── tests/test_pipeline.py # automated tests (pytest)
├── results/               # JSON / CSV metrics, comparison chart
└── requirements.txt
```

## Usage

```bash
pip install -r requirements.txt

python -m src.tfidf_model                                 # train the TF-IDF model
python -m src.predict "How to center a div with CSS?"     # -> [('css', 0.993), ('html', 0.909), ...]
python -m pytest                                          # run the tests
```

**BERT**: open `notebooks/02_bert_finetuning.ipynb` in Google Colab, enable the GPU (*Runtime → Change runtime type → T4 GPU*), then *Run all*.
