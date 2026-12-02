# Hospital-based setting: Clinical Text Classification

Code and instructions for classifying discharge summaries and
hospital reports from the hospital-based setting for a target medical condition using a classical Machine
Learning model (Random Forest).

---

## Dataset Structure

Data files must be provided in `.feather` or `.csv` format (**not included in
this repository due to privacy restrictions** — see *Data availability* in the
root README).

Each dataset file must contain:

| Column | Required | Description |
|---|---|---|
| `testo` | yes | Clinical text content (discharge summaries, admission notes, ...) |
| `guiddocumento` | no | Document unique identifier (carried along, not used as a feature) |

A positive file and a negative/control file are supplied separately; labels
are assigned automatically (positives = 1, controls = 0).

---

## Machine Learning Pipeline (Random Forest)

### Overview

The pipeline employs a dual feature-extraction architecture using Scikit-Learn's
`FeatureUnion`:

1. **`pipe_s1`**: extracts clinical diagnosis subphrases (e.g., *"Diagnosi di
   dimissione"*, *"Conclusioni diagnostiche"*) via a custom regex-based
   transformer (`ExtractSubPhrases`) and vectorizes them with a
   `CountVectorizer`.
2. **`pipe_s2`**: vectorizes the entire clinical text directly with a
   `CountVectorizer`.
3. **`FeatureUnion`**: merges both feature sets before feeding the classifier.

Hyperparameters are sampled with **`RandomizedSearchCV`** (scoring
`f1_macro`). In `kfold` mode tuning happens **inside each outer training
fold**, so the reported out-of-fold metrics are not optimistically biased by
the tuning.

### Design notes

* `ExtractSubPhrases` keeps **one window** (100 characters by default) around
  the **first** diagnosis keyword that matches, following the paper version.
  Documents with several diagnosis sections therefore contribute only the
  first match.
* `criterion` includes `log_loss`, which requires **scikit-learn ≥ 1.1**
  (enforced in `requirements.txt`).
* Stopwords are disabled by default (paper behaviour); `--stopwords it` uses
  the `nltk` Italian list (optional: `pip install nltk` and
  `python -m nltk.downloader stopwords`).

---

## How to Run

### 1. Stratified 5-Fold Cross-Validation (Default)

```bash
python hospital_based_pipeline.py \
    --data_dir "/path/to/project/data" \
    --disease_name "bronchiolitis" \
    --pos_filename "bronchioliti_fse_pos.feather" \
    --neg_filename "bronchioliti_fse_neg.feather" \
    --eval_method "kfold" \
    --n_iter 20
```

### 2. Train / Test Split (70 / 30)

```bash
python hospital_based_pipeline.py \
    --data_dir "/path/to/project/data" \
    --disease_name "bronchiolitis" \
    --pos_filename "bronchioliti_fse_pos.csv" \
    --neg_filename "bronchioliti_fse_neg.csv" \
    --eval_method "split" \
    --n_iter 20
```

### 3. Synthetic smoke run (no real data needed)

```bash
python hospital_based/hospital_based_pipeline.py \
    --data_dir data/example \
    --disease_name bronchiolitis \
    --pos_filename hospital_based_pos.csv \
    --neg_filename hospital_based_neg.csv \
    --eval_method kfold --n_iter 2
```

---

## Command Line Arguments

| Argument | Description |
|---|---|
| `--data_dir` | (required) Path to the folder containing dataset files |
| `--disease_name` | Target disease identifier, used for metadata and model naming (default: `disease`) |
| `--pos_filename` | (required) Positive cases dataset filename (`.feather` or `.csv`) |
| `--neg_filename` | (required) Negative/control cases dataset filename (`.feather` or `.csv`) |
| `--eval_method` | `kfold` or `split` (default: `kfold`) |
| `--n_iter` | Number of parameter settings sampled by `RandomizedSearchCV` (default: `20`) |
| `--stopwords` | `none` (default, paper behaviour) or `it` (nltk Italian list) |
| `--output_dir` | Where to write the `.pkl` artifact (default: `--data_dir`) |

All randomness is seeded (`random_state=42`) for reproducibility.

---

## Model Outputs & Saved Artifacts

The pipeline logs the **classification report** and **confusion matrix** to
stdout (`kfold`: out-of-fold predictions). It also saves a `.pkl` artifact
containing the fitted Scikit-Learn `Pipeline`, the report string, an ISO-8601
UTC timestamp, the full CLI arguments and the library versions of the run.

**Do not share or commit the `.pkl` file**: it embeds the vocabulary fitted on
protected clinical text (see the security note in the root README).

---

## Reproducibility

`CHANGES.md` at the repository root lists every difference between this
release and the original notebook used for the paper. For this pipeline the
fixes are defensive (clearer errors, UTC timestamps, per-file format
detection) and do not change model behaviour on valid data; the only hard
requirement introduced is `scikit-learn >= 1.1` for the `log_loss` criterion.
