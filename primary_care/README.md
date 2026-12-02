# Primary-care setting: Clinical Text Classification

Code and instructions for classifying clinical records from the primary-care setting (Pedi@net
database) across various pediatric conditions (e.g., otitis, bronchitis,
pharyngitis, sinusitis) using classical Machine Learning models.

---

## Dataset Structure

Data files must be provided in `.feather` or `.csv` format (**not included in
this repository due to privacy restrictions** — see *Data availability* in the
root README).

| Column | Required | Description |
|---|---|---|
| `diagnosi1` … `diagnosi3` | yes | Clinical text diagnoses |
| `diagnosi1_icd9` … `diagnosi3_icd9` | with `--multi_column` | Associated ICD-9 codes |
| `motivo` | no | Reason for visit (appended to the single concatenated text) |
| `guidpaziente` | no | Patient unique identifier |

A positive file and a negative/control file are supplied separately; labels
are assigned automatically (positives = 1, controls = 0).

---

## Machine Learning Pipeline

### Overview

The pipeline supports two text-vectorization architectures:

1. **Single concatenated text** (default): merges the text diagnoses, the
   ICD-9 codes and the (optional) reason for visit into a single string before
   vectorization.
2. **Multi-column processing** (`--multi_column`): uses a `ColumnTransformer`
   to vectorize diagnostic text (`testo_diag`) and ICD-9 codes (`testo_icd9`)
   separately in parallel pipelines.

Supported classifiers: **Logistic Regression** and **Linear Support Vector
Classifier (LinearSVC)** with a configurable regularization parameter `C`.

### Disease-specific text preprocessing

Custom regular expressions isolate clinical keywords and protect compound
words. Coverage depends on the architecture (unchanged from the paper
version, documented here explicitly):

| `--disease_name` | single text | `--multi_column` |
|---|---|---|
| `otite` | — (raw text) | `preprocess_otite` on `testo_diag` |
| `faringite` | `preprocess_faringite` | — |
| `bronchite` | `preprocess_bronchite` | — |
| `laringtrach`, `sinusite` | `preprocess_laringite_sinusite` | — |
| `bronchiolite`, `polmonite` | — (raw text) | — |

Keyword behaviour (see `primary_care_pipeline.py` for the exact lists):

* **Otitis**: isolates `OMA`, `OMAR` (and `otite`) while leaving longer words
  such as `parotite` or `carcinoma` untouched.
  **Known discrepancy**: some project documentation also mentions `OME`, but
  the released pipeline never included it. The code reproduces the released
  behaviour; the omission is marked with a comment where you would add it.
* **Pharyngitis / tonsillitis**: isolates `faringite`, `tonsillite`,
  `streptococco`, `sbega`, `mal` (whole words only) and protects the compound
  `faringotonsillite`.
* **Bronchitis**: separates `bronchite` / `bronchiti` from attached
  punctuation or digits.
* **Laryngotracheitis & sinusitis**: isolates `tracheite`, `laringite`,
  `sinusite`, `adenoidite`, ... and protects compounds such as
  `laringotracheite`, `rinosinusite`, `pansinusite`.

Keyword padding now respects **word boundaries** (bug fix vs the original
code: previously `oma` inside `carcinoma` and `mal` inside `malformazione`
were split). See `CHANGES.md`.

### Design notes

* ICD-9 codes are normalized (`466.0` → `466_0`) so each code behaves as one
  token.
* **Circularity caveat (important when interpreting the metrics):** positives
  are often *defined* by the same diagnosis/ICD-9 fields that are used as
  features. The model can then partially recover the label from the code
  without reading free text. For a text-only evaluation, remove the `*_icd9`
  columns (and prefer the single-text mode without ICD codes).
* Stopwords are disabled by default (paper behaviour); `--stopwords it` uses
  the `nltk` Italian list (optional: `pip install nltk` and
  `python -m nltk.downloader stopwords`).

---

## How to Run

### 1. Single Text Pipeline with Logistic Regression (5-Fold CV)

```bash
python primary_care_pipeline.py \
    --data_dir "/path/to/project/data" \
    --disease_name "faringite" \
    --pos_filename "faringite_pos.feather" \
    --neg_filename "faringite_neg.feather" \
    --classifier "logistic" \
    --c_param 10.0 \
    --eval_method "kfold"
```

### 2. Multi-Column Pipeline with LinearSVC (Train/Test Split)

```bash
python primary_care_pipeline.py \
    --data_dir "/path/to/project/data" \
    --disease_name "otite" \
    --pos_filename "otite_pos.csv" \
    --neg_filename "otite_neg.csv" \
    --multi_column \
    --classifier "linearsvc" \
    --c_param 1.0 \
    --eval_method "split"
```

### 3. Synthetic smoke run (no real data needed)

```bash
python primary_care/primary_care_pipeline.py \
    --data_dir data/example \
    --disease_name bronchiolite \
    --pos_filename primary_care_pos.csv \
    --neg_filename primary_care_neg.csv \
    --multi_column --classifier linearsvc --eval_method split
```

---

## Command Line Arguments

| Argument | Description |
|---|---|
| `--data_dir` | (required) Path to the folder containing dataset files |
| `--disease_name` | (required) `bronchiolite`, `otite`, `faringite`, `bronchite`, `laringtrach`, `sinusite`, `polmonite` |
| `--pos_filename` | (required) Positive cases dataset filename (`.feather` or `.csv`) |
| `--neg_filename` | (required) Negative/control cases dataset filename (`.feather` or `.csv`) |
| `--multi_column` | Vectorize diagnosis text and ICD-9 codes separately via `ColumnTransformer` |
| `--classifier` | `logistic` or `linearsvc` (default: `logistic`) |
| `--c_param` | Regularization parameter C (default: `10.0`) |
| `--eval_method` | `kfold` or `split` (default: `kfold`) |
| `--stopwords` | `none` (default, paper behaviour) or `it` (nltk Italian list) |
| `--output_dir` | Where to write the `.pkl` artifact (default: `--data_dir`) |

All randomness is seeded (`random_state=42`) for reproducibility.

---

## Model Outputs & Saved Artifacts

The pipeline prints the **classification report** and **confusion matrix** to
stdout (`kfold`: out-of-fold predictions) and exports a timestamped `.pkl`
artifact: fitted `Pipeline`, metrics, ISO-8601 UTC timestamp, full CLI
arguments and library versions.

**Do not share or commit the `.pkl` file**: it embeds the vocabulary fitted on
protected clinical text (see the security note in the root README).
