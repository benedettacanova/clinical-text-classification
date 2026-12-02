#!/usr/bin/env python3
"""Hospital-based setting clinical text classification pipeline (Random Forest baseline).

Classifies discharge summaries / hospital reports from the hospital-based setting for a target
medical condition using classical machine learning:

  * ``pipe_s1`` : regex extraction of diagnosis sub-phrases
    (:class:`ExtractSubPhrases`) + ``CountVectorizer``
  * ``pipe_s2`` : ``CountVectorizer`` over the whole text
  * ``FeatureUnion`` of the two feeding a ``RandomForestClassifier``

Hyperparameters are sampled with ``RandomizedSearchCV``. Evaluation is either
5-fold stratified cross-validation (out-of-fold predictions) or a stratified
70/30 train/test split.

Dataset files (``.feather`` or ``.csv``, NOT included: protected clinical
data) must contain a ``testo`` column (clinical text). A ``guiddocumento``
column (document id) is carried along when present in both files.

NOTE (reproducibility): behaviour is intentionally kept identical to the
version used for the paper, except for the bug fixes listed in ``CHANGES.md``.
The original notebooks are archived with the project maintainers.
"""

import argparse
import os
import pickle
import re
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import randint, uniform
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import FeatureUnion, Pipeline

# ============================================================
# 1. STOPWORDS CONFIGURATION
# ============================================================
# Default is NO stopwords (this is what the released/paper pipeline uses).
# Pass --stopwords it to try the nltk Italian list (optional dependency:
# `pip install nltk` then `python -m nltk.downloader stopwords`).
IT_STOP_WORDS = []

# ============================================================
# 2. CUSTOM TRANSFORMER & REGEX EXTRACTOR
# ============================================================
DIAGNOSIS_PHRASES = [
    r"Diagnosi di dimissione", r"Diagnosi", r"Dimettiamo in data odierna",
    r"Si pone pertanto la seguente diagnosi", r"Diagnosi:", r"Si ricovera per",
    r"Relazione Medica", r"ESITO DIMISSIONE A DOMICILIO", r"dimessa con",
    r"ricoverata presso il nostro Reparto il \d{1,2}/\d{1,2}(/\d{2,4})? per",
    r"Diagnosi principale e secondarie codificata con ICD9CM", r"Conclusioni:",
    r"Dimettiamo in data odierna .+ ricoverata dalla sera del \d{1,2}/\d{1,2}(/\d{2,4})? per",
    r"Si dimette in data odierna \".+\", nato il \".+\", ricoverato in data \d{1,2}/\d{1,2}(/\d{2,4})? presso il nostro reparto per",
    r"Dimettiamo in data odierna \".+\" ricoverata \".+\" per", r"dg:", r"Conclusioni diagnostiche", r"motivo del ricovero",
    r"DIAGNOSI CONCLUSIVA",
]


def extract_diagnosis_context(text, phrases, lWindow=0, rWindow=100):
    """Return a text window around the FIRST diagnosis-keyword match.

    Design note (matches the paper): only the first phrase that matches in
    the document is used, together with a ``rWindow``-character window after
    it. Documents with several diagnosis sections therefore contribute only
    the first one.
    """
    if text is None:
        return ""
    text = str(text)
    if text == "":
        return ""
    for phrase in phrases:
        match = re.search(phrase, text, re.IGNORECASE)
        if match:
            start_idx = max(0, match.start() - lWindow)
            end_idx = min(len(text), match.end() + rWindow)
            return text[start_idx:end_idx]
    return ""


class ExtractSubPhrases(BaseEstimator, TransformerMixin):
    """Custom Scikit-Learn Transformer to isolate diagnosis contexts from clinical records."""

    def __init__(self, lWindow=0, rWindow=100):
        self.lWindow = lWindow
        self.rWindow = rWindow

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [
            extract_diagnosis_context(el, DIAGNOSIS_PHRASES, lWindow=self.lWindow, rWindow=self.rWindow)
            for el in X
        ]


# ============================================================
# 3. CLI ARGUMENT PARSER
# ============================================================

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Shallow Learning Model (RandomForest Hospital-based setting NLP Pipeline) - Generalized for Medical Text Classification"
    )
    parser.add_argument("--data_dir", type=str, required=True, help="Path to data directory")
    parser.add_argument("--disease_name", type=str, default="disease", help="Target disease name")
    parser.add_argument("--pos_filename", type=str, required=True, help="Filename of positive dataset (.feather or .csv)")
    parser.add_argument("--neg_filename", type=str, required=True, help="Filename of negative/control dataset (.feather or .csv)")
    parser.add_argument("--eval_method", type=str, default="kfold", choices=["kfold", "split"],
                        help="Evaluation method: K-Fold Cross-Validation or Train/Test Split")
    parser.add_argument("--n_iter", type=int, default=20, help="Number of iterations for RandomizedSearchCV")
    parser.add_argument("--stopwords", type=str, default="none", choices=["none", "it"],
                        help="Stopword list passed to the CountVectorizers (default: none, i.e. paper behaviour)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Where to write the .pkl artifact (default: same folder as --data_dir)")
    return parser.parse_args(argv)


def load_stopwords(choice):
    """Resolve --stopwords into a list usable by CountVectorizer (or None)."""
    if choice == "none" or not IT_STOP_WORDS:
        if choice == "it" and not IT_STOP_WORDS:
            try:
                from nltk.corpus import stopwords  # optional dependency
                return stopwords.words("italian")
            except Exception as exc:  # pragma: no cover - optional path
                print(f"[WARN] Could not load nltk Italian stopwords ({exc}); falling back to no stopwords.")
                return None
        return None
    return IT_STOP_WORDS


# ============================================================
# 4. DATA LOADING
# ============================================================

def read_table(path):
    """Read a dataset file, format chosen per file from its extension."""
    if path.endswith(".feather"):
        return pd.read_feather(path)
    return pd.read_csv(path)


def load_dataset(data_dir, pos_filename, neg_filename):
    """Load positive/negative tables, validate columns and concatenate them."""
    pos_path = os.path.join(data_dir, pos_filename)
    neg_path = os.path.join(data_dir, neg_filename)

    df_pos = read_table(pos_path)
    df_pos["label"] = 1
    df_neg = read_table(neg_path)
    df_neg["label"] = 0

    for name, df in (("positive", df_pos), ("negative", df_neg)):
        missing = [c for c in ("testo",) if c not in df.columns]
        if missing:
            sys.exit(f"[ERROR] The {name} file has no column(s): {missing}. "
                     f"A 'testo' column with the clinical text is required.")

    # 'guiddocumento' is optional but must be consistently present/absent.
    has_guid = "guiddocumento" in df_pos.columns and "guiddocumento" in df_neg.columns
    columns = (["guiddocumento"] if has_guid else []) + ["testo", "label"]

    merged_df = pd.concat([df_pos[columns], df_neg[columns]], ignore_index=True)
    testo = merged_df["testo"].astype("object")
    merged_df["testo"] = testo.where(testo.notna(), "")
    return merged_df


# ============================================================
# 5. MAIN EXECUTION PIPELINE
# ============================================================

def build_pipeline(stop_words):
    pipe_s1 = Pipeline([
        ("esp", ExtractSubPhrases()),
        ("cv1", CountVectorizer(stop_words=stop_words)),
    ])

    pipe_s2 = Pipeline([
        ("cv2", CountVectorizer(stop_words=stop_words)),
    ])

    preprocessor = FeatureUnion(transformer_list=[
        ("pipe_s1", pipe_s1),
        ("pipe_s2", pipe_s2),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(random_state=42)),
    ])


PARAM_DISTRIBUTIONS = {
    "preprocessor__pipe_s1__cv1__min_df": [1, 2, 3],
    "preprocessor__pipe_s1__cv1__ngram_range": [(1, 1), (1, 2), (1, 3)],
    "preprocessor__pipe_s2__cv2__min_df": [1, 2, 3, 5],
    "preprocessor__pipe_s2__cv2__ngram_range": [(1, 1), (1, 2), (1, 3)],
    "classifier__n_estimators": randint(80, 200),
    "classifier__max_features": uniform(0.2, 0.6),
    "classifier__min_samples_leaf": randint(1, 6),
    "classifier__min_samples_split": randint(2, 10),
    # 'log_loss' requires scikit-learn >= 1.1 (see requirements.txt)
    "classifier__criterion": ["gini", "entropy", "log_loss"],
}


def main(argv=None):
    args = parse_args(argv)
    print(f"\n{'=' * 60}")
    print(f"--- Hospital-based setting NLP Pipeline: {args.disease_name.upper()} ---")
    print(f"{'=' * 60}")

    merged_df = load_dataset(args.data_dir, args.pos_filename, args.neg_filename)
    stop_words = load_stopwords(args.stopwords)

    full_pipeline = build_pipeline(stop_words)

    # ------------------------------------------------------------
    # Model Training & Evaluation
    # ------------------------------------------------------------
    merged_df2 = merged_df.copy()

    if args.eval_method == "kfold":
        print("[INFO] Executing evaluation: 5-Fold Stratified Cross-Validation")
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        merged_df2["pred"] = 0

        for train_index, test_index in kf.split(merged_df2, merged_df2["label"]):
            X_train = merged_df2.loc[train_index, "testo"]
            X_test = merged_df2.loc[test_index, "testo"]
            y_train = merged_df2.loc[train_index, "label"].astype(int)

            search = RandomizedSearchCV(
                full_pipeline,
                param_distributions=PARAM_DISTRIBUTIONS,
                n_iter=args.n_iter,
                cv=3,
                scoring="f1_macro",
                n_jobs=-1,
                random_state=42,
                verbose=0,
            )
            search.fit(X_train, y_train)
            merged_df2.loc[test_index, "pred"] = search.best_estimator_.predict(X_test)

        # Refit model on whole dataset for export artifact
        print("[INFO] Fitting final model artifact on the full dataset...")
        final_search = RandomizedSearchCV(
            full_pipeline, param_distributions=PARAM_DISTRIBUTIONS, n_iter=args.n_iter,
            cv=5, scoring="f1_macro", n_jobs=-1, random_state=42,
        )
        final_search.fit(merged_df2["testo"], merged_df2["label"].astype(int))
        best_model = final_search.best_estimator_

        report = classification_report(merged_df2["label"], merged_df2["pred"])
        print("\nConfusion Matrix (out-of-fold):")
        print(confusion_matrix(merged_df2["label"], merged_df2["pred"]))

    else:
        print("[INFO] Executing evaluation: Train/Test Split (70/30) with RandomizedSearchCV")
        X_train, X_test, y_train, y_test = train_test_split(
            merged_df2["testo"],
            merged_df2["label"].astype(int),
            test_size=0.3,
            random_state=42,
            stratify=merged_df2["label"].astype(int),
        )

        random_search = RandomizedSearchCV(
            full_pipeline,
            param_distributions=PARAM_DISTRIBUTIONS,
            n_iter=args.n_iter,
            cv=5,
            scoring="f1_macro",
            n_jobs=-1,
            random_state=42,
            verbose=1,
        )
        random_search.fit(X_train, y_train)
        best_model = random_search.best_estimator_

        y_pred = best_model.predict(X_test)
        report = classification_report(y_test, y_pred)

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

    print(f"\n--- Classification Report for: {args.disease_name} ---")
    print(report)

    # ------------------------------------------------------------
    # Model Artifact Serialization
    # ------------------------------------------------------------
    # UTC timestamp (the filename suffix 'Z' must actually mean UTC).
    dtn = datetime.now(timezone.utc)
    fn_pkl = dtn.strftime("%Y_%m_%dT%H_%M_%SZ___") + f"{args.disease_name}_hospital_based.pkl"
    out_dir = args.output_dir or args.data_dir
    os.makedirs(out_dir, exist_ok=True)
    pkl_full_path = os.path.join(out_dir, fn_pkl)

    metadata = {
        "clsfPipe": best_model,
        "classification_report": report,
        "datetime": dtn.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "subject": args.disease_name,
        "source": "hospital_based_records",
        "cli_args": vars(args),
        "versions": {
            "python": sys.version.split()[0],
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }

    with open(pkl_full_path, "wb") as f:
        pickle.dump(metadata, f)
    print(f"[INFO] Model artifact successfully saved to: {pkl_full_path}\n")
    return metadata


if __name__ == "__main__":
    main()
