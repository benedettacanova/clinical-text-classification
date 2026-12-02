# Clinical Text Classification — Classical ML Baselines

Scikit-learn baselines for classifying pediatric clinical documents by
medical condition. These are the **shallow-learning pipelines** that preceded
(and served as comparison baselines for) later LLM-based classification work
on the same corpora.

Two settings are provided:

| Folder | Documents | Features | Classifier |
|---|---|---|---|
| [`hospital_based/`](hospital_based/) | discharge summaries / hospital reports | diagnosis-subphrase regex extraction + full text (word counts) | Random Forest with `RandomizedSearchCV` tuning |
| [`primary_care/`](primary_care/) | records from the primary-care setting (diagnoses + ICD-9 codes, Pedi@net database) | word counts over diagnoses and/or ICD-9 codes | Logistic Regression / LinearSVC |

> **Paper reference.** This code accompanies our published evaluation of these
> baselines. See [`CITATION.cff`](CITATION.cff) and the root README citation
> section. <!-- TODO(maintainer): replace with the actual paper citation -->
>
> **Reproducibility.** The released code is behaviour-identical to the version
> used for the paper, except for the explicitly listed bug fixes in
> [`CHANGES.md`](CHANGES.md). Results depend on the exact library versions;
> the versions used for the paper are recorded in the saved artifacts of each
> run.

---

## Repository structure

```
.
├── hospital_based/       # hospital-based setting pipeline (Random Forest) + README
├── primary_care/         # primary-care setting pipeline (LogReg / LinearSVC) + README
├── notebooks/            # example run on synthetic data
├── data/example/         # SYNTHETIC example datasets (no real data)
├── scripts/              # generator for the synthetic example data
├── tests/                # unit tests for the text preprocessing
└── requirements.txt
```

## Installation

Python 3.8+ is supported; Python 3.11 was used for CI.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Quickstart (synthetic data)

The datasets behind the paper are protected clinical records and **cannot be
shared** (see [Data availability](#data-availability)). The repository ships
a small *synthetic* dataset so that everything can still be run end-to-end:

```bash
# Hospital-based setting: 5-fold CV, quick hyperparameter sampling
python hospital_based/hospital_based_pipeline.py \
    --data_dir data/example \
    --disease_name bronchiolitis \
    --pos_filename hospital_based_pos.csv \
    --neg_filename hospital_based_neg.csv \
    --eval_method kfold --n_iter 2

# Primary-care setting: multi-column pipeline, train/test split
python primary_care/primary_care_pipeline.py \
    --data_dir data/example \
    --disease_name bronchiolite \
    --pos_filename primary_care_pos.csv \
    --neg_filename primary_care_neg.csv \
    --multi_column --classifier linearsvc --eval_method split
```

Each run prints the classification report and confusion matrix, and saves a
timestamped `.pkl` artifact (see the security note below).

## Tests & CI

```bash
pip install pytest
pytest -q
```

GitHub Actions (`.github/workflows/ci.yml`) runs the unit tests plus a smoke
run of both pipelines on the synthetic data for every push/PR.

## Your own data

See the per-pipeline READMEs for the required columns:
[Hospital-based setting](hospital_based/README.md#dataset-structure) ·
[Primary-care setting](primary_care/README.md#dataset-structure).

## Methodological notes (please read before citing)

* **ICD-9 features can be circular.** In the primary-care setting positives are
  often *defined* by diagnosis codes; feeding the same ICD-9 codes as
  features measures "can the model recover the code" more than "can the model
  read text". To measure text-only performance, drop the `*_icd9` columns.
* **Diagnosis extraction is first-match-only.** The hospital-based setting extractor keeps
  a single window around the first diagnosis keyword found, by design
  (paper version); documents with several diagnosis sections contribute only
  the first one.
* **Stopwords are off by default** (`--stopwords none`, the paper behaviour).
  An Italian list from `nltk` is available via `--stopwords it` if you want it.
* **Small samples ⇒ wide intervals.** With a few hundred documents per
  condition, prefer macro-F1 / MCC and report uncertainty.

## Data availability

The real datasets are patient records stored in protected hospital databases
(Pedi@net and hospital-based setting document archives). They contain personal health
information and cannot be publicly distributed. Please open a GitHub issue or
contact the maintainer to discuss data-access requests through the appropriate
institutional channels.

## Security note on saved models

Pipelines save `.pkl` artifacts that embed the fitted vocabulary built on
protected clinical text:

* **do not share or commit** `.pkl` files (the `.gitignore` blocks them);
* unpickling executes arbitrary code — only load artifacts you produced
  yourself (prefer `joblib` and model cards if you must distribute models).

## Citation

<!-- TODO(maintainer): replace with the actual paper citation -->
If you use this code, please cite the associated paper and the software via
[`CITATION.cff`](CITATION.cff).

## License

[MIT](LICENSE) © 2026 Benedetta Canova
