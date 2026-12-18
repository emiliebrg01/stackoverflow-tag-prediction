# Stack Overflow tag prediction — TF-IDF vs BERT

**From PoC to Prod** course project (EPF, 5th year).

Given the **title** of a Stack Overflow question, we automatically predict its **tags** (`python`, `c#`, `sql`…). A question can have several tags: this is **multi-label classification**.

Two approaches are compared on **the same data split**:

1. **Classic Data Science**: TF-IDF (words + character n-grams) + *One-vs-Rest* logistic regression.
2. **Deep Learning**: fine-tuning **BERT** (`bert-base-uncased`).

A third model, an **ensemble** of both, gives the best score.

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

| Metric | TF-IDF + LogReg | Fine-tuned BERT | Ensemble (0.4 BERT + 0.6 TF-IDF) |
|---|---|---|---|
| **Micro F1** | 0.561 | 0.562 | **0.583** |
| Macro F1 | 0.512 | 0.494 | **0.521** |
| Precision (micro) | **0.616** | 0.605 | 0.595 |
| Recall (micro) | 0.516 | 0.524 | **0.573** |
| Precision@1 | 0.655 | 0.676 | **0.699** |
| Training time | **9 s (CPU)** | 340 s (T4 GPU) | 349 s |
| Prediction time | **0.3 ms / question (CPU)** | 0.9 ms / question (GPU) | 1.1 ms / question |
| Model size | **13.5 MB** | 438 MB | 452 MB |

![Comparison of the models](results/comparison.png)

### Conclusion

- **TF-IDF and BERT alone are tied** (micro F1 of 0.56). BERT is slightly better on the top predicted tag, TF-IDF on rare tags.
- **The ensemble is the best model** (+2.2 points of micro F1, better on almost every metric): the two models make different mistakes, so averaging their probabilities helps. The weight is tuned on validation.
- **Why BERT alone doesn't do better**:
  - titles are short (~8 words) and often contain the tag itself, so keywords are enough;
  - there is little data (2,866 titles);
  - the tokenizer splits technical vocabulary poorly (`c#` → `c` + `#`).
- **Very different cost**: BERT (and therefore the ensemble) takes ~40× longer to train, is ~33× larger and needs a GPU.
- **Production recommendation**:
  - **TF-IDF** for a lightweight service (no GPU, interpretable), at the cost of 2 points;
  - **the ensemble** if quality matters most and a GPU is available.
- **Next steps**: more context (question bodies, more data), or a model pre-trained on code such as CodeBERT.

**BERT iteration.** The first run gave micro F1 = 0.48 and macro F1 = 0.23: the model was stuck on "no tag", undertrained and ignored rare tags. After adding `pos_weight`, a higher learning rate, more epochs and a smaller batch, it reaches 0.56 and 0.49. Details in notebook 02.

### Optimizations

- **All models**: decision threshold tuned on validation (instead of 0.5), at least one tag predicted per question.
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

## Model versioning

Trained models are published on the Hugging Face Hub: [emiliebrg01/stackoverflow-tagger](https://huggingface.co/emiliebrg01/stackoverflow-tagger).
Each release is a tag (`v1.0.0`, `v1.1.0`…), so any former version can be restored:

```bash
python -m src.registry list                      # published versions
python -m src.registry pull --version v1.0.0     # download a version into models/downloaded/
```

A new version is published from the last cell of notebook 02, after training (increase `VERSION` each time).

### Light version for a small server (`v1.1.0`)

`v1.0.0` needs PyTorch and ~920 MB of RAM to serve the three models: too much for a free cloud server (512 MB).
`v1.1.0` is the same model made lighter by `src/compress.py`:

- BERT is exported to **ONNX** and **quantized to int8** (weights stored on 8 bits instead of 32);
- it runs with `onnxruntime`, **without PyTorch**;
- the BERT threshold and the ensemble threshold are tuned again on validation.

| | v1.0.0 (PyTorch) | v1.1.0 (ONNX int8) |
|---|---|---|
| BERT size | 438 MB | **110 MB** |
| API memory (peak, batch of 1,000 titles) | ~920 MB | **375 MB** |
| BERT time per question (1 CPU thread) | 82 ms | **9 ms** |
| Test micro F1, BERT alone | **0.562** | 0.544 |
| Test micro F1, ensemble | 0.583 | **0.586** |

BERT alone loses 2 points, but the ensemble (the default model) keeps its accuracy.

```bash
python -m src.compress --source v1.0.0 --version v1.1.0          # build models/bundle_light and print its test scores
python -m src.compress --source v1.0.0 --version v1.1.0 --push   # ... and publish it
```

## API (FastAPI)

```bash
uvicorn api.main:app --reload        # then open http://127.0.0.1:8000/docs
```

The model is downloaded from the Hugging Face Hub at startup (cached afterwards).
Set `MODEL_VERSION=v1.1.0` to pin a version (default: latest).
With a light version (`v1.1.0` or later), the API only needs `requirements-api.txt` (no PyTorch).
On a server with a fraction of a CPU, set `BERT_THREADS=1`.

| Method | Endpoint | Input | Output |
|---|---|---|---|
| GET | `/health` | | `{"status": "ok"}` |
| GET | `/model` | | loaded version: each model with its test scores and data sizes, known tags, examples, limits, links |
| POST | `/predict` | `{"title": "...", "model": "ensemble", "top_k": 3}` | tags of one question |
| POST | `/predict/batch/json` | `{"titles": [...], "model": "ensemble", "top_k": 3}` | batch in JSON: tags of up to 1,000 questions |
| POST | `/predict/batch/csv?model=ensemble&top_k=3` | CSV file with a `title` column | batch in CSV: same CSV + `predicted_tags`, `predicted_scores` |

- `model` is `ensemble` (default), `tfidf` or `bert`.
- `top_k` (1 to 10) is the number of tags to return: the most likely ones. Leave it out for the automatic mode: every tag above the model's decision threshold (at least one).

For each model, `/model` gives:
- test scores: micro and macro F1, precision, recall, top-1 precision, decision threshold;
- numbers of training, validation and test questions, and the dataset version (from versions published by the retraining workflow);
- size.

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"title": "How to center a div with CSS?"}'
# {"model":"ensemble","version":"v1.0.0","title":"How to center a div with CSS?",
#  "tags":[{"tag":"css","score":0.995},{"tag":"html","score":0.891}]}
```

## Web interface: Tag-Rex (Streamlit)

![Tag-Rex, the web interface](docs/tag-rex.png)

```bash
uvicorn api.main:app                  # terminal 1: the API
streamlit run app/streamlit_app.py    # terminal 2: the interface, http://localhost:8501
```

- **One question**: type a title, or click one of the examples, and get the suggested tags ranked by confidence.
- **Many questions**: paste several titles (one per line) or upload a CSV file with a `title` column (a template can be downloaded). Results come as summary figures, a table, and a CSV to download.
- **Left panel**: choice of the model (ensemble, TF-IDF or BERT) and of the number of tags (*Auto* or 1 to 10).
  It also shows the card of the chosen model: test scores and numbers of training / validation / test questions.
- **The models**: the three models of the version side by side, and the list of the tags they know.
- The header shows whether the prediction service is online and which model version it serves.
- **Everything shown comes from the API** (`GET /model`): models, scores, tags, examples, limits and links. Nothing about the model is written in the interface.

**The mascot grows with the model.** Its growth stage depends on the test micro F1 of the published version, so a better release makes it evolve:

| Stage | Egg | Hatchling | Juvenile | Adult | Tyrant |
|---|---|---|---|---|---|
| Test micro F1 | < 0.40 | 0.40 – 0.55 | 0.55 – 0.70 | 0.70 – 0.85 | ≥ 0.85 |

`v1.0.0` (F1 = 0.583) is a **Juvenile**. The T-rex also reacts to the page: its eyes follow the mouse, it leans in while you type, opens its jaw on hover, roars the predicted tags, and falls asleep when the API is offline.

The interface calls the API at `API_URL` (default: `http://127.0.0.1:8000`). Its look is set in `.streamlit/config.toml` (theme colors), `app/assets/` (CSS and T-rex drawing) and `app/trex_widget.py` (mascot behaviour).

## Deployment (Render)

The API and the interface run as two free web services on [Render](https://render.com), described in `render.yaml`:

| Service | Installs | Starts | Settings |
|---|---|---|---|
| `tag-rex-api` | `requirements-api.txt`, then downloads the model | `uvicorn api.main:app` | `MODEL_VERSION=main` (latest version), `BERT_THREADS=1`, `MAX_TITLES=200`, `MAX_FILE_ROWS=500` |
| `tag-rex` | `requirements-app.txt` | `streamlit run app/streamlit_app.py` | `API_URL` = public address of the API |

To deploy: Render dashboard → *New* → *Blueprint* → pick this GitHub repository. Every `git push` on `main` deploys again.

Free plan limits, and how the project copes with them:

- **512 MB of RAM**: the light model version (`v1.1.0`, BERT in ONNX int8, no PyTorch) uses ~350 MB.
- **0.1 CPU**: BERT is slow, so batches are limited to 200 titles (JSON) and 500 rows (CSV).
- **Sleep after 15 minutes without traffic**: the first visit then takes about a minute. The interface waits for the API to wake up instead of reporting it offline.

## Retraining workflow (GitHub Actions)

New questions are asked on Stack Overflow every day. The workflow `.github/workflows/retrain.yml` uses them to keep the model up to date.
Start it by hand: **Actions** tab → *Collect data and retrain TF-IDF* → **Run workflow**. It takes about 3 minutes.

1. **Collect**: questions asked since the last run, from the [Stack Exchange API](https://api.stackexchange.com) (`src/collect.py`).
   - Only questions at least 7 days old are taken, so their tags have been checked by the community.
   - Downvoted questions are skipped.
   - The first run collects the last 90 days.
2. **Republish the data**: new version of the dataset [emiliebrg01/stackoverflow-questions](https://huggingface.co/datasets/emiliebrg01/stackoverflow-questions), tagged with its date (`src/dataset.py`).
3. **Retrain TF-IDF** on all the data, and tune the ensemble weight again (`src/retrain.py`).
   - The model keeps the same 86 tags, because BERT is not retrained (it needs a GPU).
   - The original questions keep their train / validation / test split, and the new ones get their own. So BERT is never evaluated on questions it was trained on.
4. **Compare** the retrained model with the one in production, on the same test set (original + new questions).
5. **Publish** a new model version (`v1.2.0`, `v1.3.0`…) only if the ensemble is not worse. Then **redeploy** the API on Render.

The report (questions collected, scores, decision) is shown on the run page.
Options of the *Run workflow* button:

- untick *publish* for a dry run;
- tick *force* to publish the model even if it is worse.

Local equivalent:

```bash
python -m src.retrain --no-publish    # dry run: collect, train, compare; publish nothing
```

Repository secrets (*Settings* → *Secrets and variables* → *Actions*):

| Secret | |
|---|---|
| `HF_TOKEN` | Hugging Face token with write access (required) |
| `RENDER_DEPLOY_HOOK` | deploy hook of the `tag-rex-api` service (optional: without it, the API loads the new version at its next start) |
| `STACKEXCHANGE_KEY` | [stackapps.com](https://stackapps.com/apps/oauth/register) key (optional: raises the API quota from 300 to 10,000 calls a day) |

Example of a first run: 1,665 questions collected (1,083 with at least one of the 86 tags).
On the 781 test questions, the ensemble goes from 0.564 to 0.582 micro F1.

## Project structure

```
├── .streamlit/config.toml # interface theme (colors)
├── .github/workflows/
│   └── retrain.yml        # collect data, republish it, retrain TF-IDF (GitHub Actions)
├── api/main.py            # REST API (FastAPI)
├── app/
│   ├── streamlit_app.py   # web interface (Streamlit), calls the API
│   ├── trex_widget.py     # interactive mascot that grows with the model's F1
│   └── assets/            # CSS + T-rex drawing (SVG)
├── data/
│   ├── stackoverflow_posts.csv
│   └── sample_questions.csv         # example file for /predict/batch/csv
├── docs/tag-rex.png       # screenshot of the interface
├── notebooks/
│   ├── 01_exploration_tfidf.ipynb   # exploration + TF-IDF model (runs locally)
│   └── 02_bert_finetuning.ipynb     # BERT fine-tuning, ensemble + comparison (Colab, GPU)
├── src/
│   ├── preprocessing.py   # loading, tag filtering, stratified split
│   ├── metrics.py         # metrics and threshold tuning (shared by all models)
│   ├── tfidf_model.py     # TF-IDF model training
│   ├── bert_model.py      # BERT training and prediction
│   ├── ensemble.py        # weighted average of both models (weight tuned on validation)
│   ├── collect.py         # new questions from the Stack Exchange API
│   ├── dataset.py         # versioned dataset on the Hugging Face Hub
│   ├── retrain.py         # retraining workflow: data -> TF-IDF -> comparison -> new version
│   ├── registry.py        # versioned model releases on the Hugging Face Hub
│   ├── compress.py        # light version: BERT to ONNX int8, thresholds tuned again
│   ├── tagger.py          # loads a published version and predicts (TF-IDF, BERT or ensemble)
│   └── predict.py         # command-line prediction (TF-IDF)
├── tests/                 # automated tests (pytest): pipeline, API, mascot growth, retraining
├── results/               # JSON / CSV metrics, comparison chart
├── render.yaml            # deployment on Render (API + interface)
├── requirements.txt       # everything (training, notebooks, API, interface, tests)
├── requirements-api.txt   # the API alone, for the server (no PyTorch)
└── requirements-app.txt   # the interface alone, for the server
```

## Usage

```bash
pip install -r requirements.txt

python -m src.tfidf_model                                 # train the TF-IDF model
python -m src.predict "How to center a div with CSS?"     # -> [('css', 0.993), ('html', 0.909), ...]
python -m pytest                                          # run the tests
```

**BERT**: open `notebooks/02_bert_finetuning.ipynb` in Google Colab, enable the GPU (*Runtime → Change runtime type → T4 GPU*), then *Run all*.
