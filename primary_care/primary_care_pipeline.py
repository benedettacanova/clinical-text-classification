#!/usr/bin/env python3
"""Primary-care setting clinical text classification pipeline (shallow-learning baseline).

Classifies clinical records from the primary-care setting (Pedi@net database) for a target
pediatric condition using classical machine learning:

  * Single concatenated text  : diagnoses + ICD-9 codes + (optional) reason
    for visit vectorized with one ``CountVectorizer`` + logistic regression
    or ``LinearSVC``.
  * Multi-column (``--multi_column``) : diagnosis text and ICD-9 codes
    vectorized separately through a ``ColumnTransformer``.

Disease-specific regex preprocessing isolates keywords such as ``OMA``,
``faringite``, ``bronchite`` and protects compound terms
(``faringotonsillite``, ``rinosinusite``, ``parotite``, ...).

Dataset files (``.feather`` or ``.csv``, NOT included: protected clinical
data) must contain ``diagnosi1``..``diagnosi3`` and, for ``--multi_column``,
also ``diagnosi1_icd9``..``diagnosi3_icd9``. ``motivo`` and ``guidpaziente``
are optional.

NOTE (reproducibility): behaviour is intentionally kept identical to the
version used for the paper, except for the bug fixes listed in ``CHANGES.md``
(e.g. word-boundary matching for the ``oma``/``mal`` keywords). The original
notebooks are archived with the project maintainers.
"""

import argparse
import os
import pickle
import re
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# ============================================================
# 1. STOPWORDS CONFIGURATION
# ============================================================
# Default is NO stopwords (this is what the released/paper pipeline uses).
# Pass --stopwords it to try the nltk Italian list (optional dependency:
# `pip install nltk` then `python -m nltk.downloader stopwords`).
IT_STOP_WORDS = []

# ============================================================
# 2. HELPER PREPROCESSING & DOMAIN-SPECIFIC TEXT FUNCTIONS
# ============================================================


def process_icd9(icd_code):
    """Replaces dots in ICD-9 codes with underscores to treat them as unique single tokens."""
    return str(icd_code).replace(".", "_")


def preprocess_otite(testo: str) -> str:
    """Inserts spaces around critical otitis keywords (OMA, OMAR) avoiding false positives.

    KNOWN DISCREPANCY (see README / CHANGES.md): the accompanying paper text
    also mentions ``OME``, but the released pipeline never included it. The
    keyword list below reproduces the paper version; add ``'ome'`` only if
    you knowingly want to change the model behaviour.

    Fix applied vs the original code: keywords must start at a word boundary,
    otherwise every ``-oma`` word (carcinoma, granuloma, ...) was split and
    produced spurious ``oma`` tokens.
    """
    parole_chiave = ["parotite", "omar", "otite", "oma"]
    pattern = rf'(?i)(?<![a-zA-Z])({"|".join(parole_chiave)})(\S*)'

    def separa_match(m):
        chiave, suffisso = m.group(1), m.group(2)
        if chiave.lower() == "omar":
            return f" {chiave} " if not suffisso else f"{chiave} {suffisso}"
        if chiave.lower() == "oma":
            return f"{chiave} {suffisso}" if suffisso else f"{chiave}"
        return f" {chiave} {suffisso}".strip()

    # The leading '(?<![a-zA-Z])' prevents matches inside longer words
    # ('carcinoma', 'parotite', ...) so no per-word exception list is needed.
    testo = re.sub(pattern, separa_match, str(testo))
    return re.sub(r"\s{2,}", " ", testo).strip()


def _pad_with_placeholders(testo, protette, semplici):
    """Protect `protette` via placeholders, pad `semplici` as whole words, restore."""
    placeholders = {p.lower(): f"__PH_{i}__" for i, p in enumerate(protette)}
    for p, ph in placeholders.items():
        testo = re.sub(p, ph, testo, flags=re.IGNORECASE)
    for p in semplici:
        # '\b...\b' is a fix vs the original code: without boundaries, keys
        # like 'mal' shredded unrelated words ('malformazione' -> 'mal formazione').
        testo = re.sub(rf"(?i)\b{p}\b", f" {p} ", testo)
    for original, ph in placeholders.items():
        testo = testo.replace(ph, original)
    for p in protette:
        testo = re.sub(p, f" {p} ", testo, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", testo).strip()


def preprocess_faringite(testo: str) -> str:
    """Protects compound terms using placeholders and pads target pharyngitis/tonsillitis keywords."""
    composte = ["faringotonsillite"]
    semplici = ["faringite", "tonsillite", "faringodinia", "streptococco", "sbega", "mal"]
    return _pad_with_placeholders(str(testo), composte, semplici)


def preprocess_bronchite(testo: str) -> str:
    """Pads 'bronchite' variants with spaces when attached to punctuation or digits."""
    parole = ["bronchite", "bronchiti"]
    letters_or_symbols = "A-Za-zÀ-ÖØ-öø-ÿ0-9_"
    testo = str(testo)
    for parola in parole:
        testo = re.sub(rf"(?<=[" + letters_or_symbols + r"])" + parola, rf" {parola}", testo, flags=re.IGNORECASE)
        testo = re.sub(parola + rf"(?=[" + letters_or_symbols + r"])", rf"{parola} ", testo, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", testo).strip()


def preprocess_laringite_sinusite(testo: str, disease_type: str) -> str:
    """Isolates relevant tokens for laryngotracheitis and sinusitis while managing compound words."""
    testo = str(testo)
    if disease_type == "laringtrach":
        composte = ["laringotracheite", "tracheobronchite", "faringotracheite"]
        semplici = ["tracheite", "laringite", "laringospasmo", "tracheale"]
    elif disease_type == "sinusite":
        composte = ["rinosinusite", "pansinusite", "rinoadenoidite"]
        semplici = ["sinusite", "adenoidite"]
    else:
        return testo
    return _pad_with_placeholders(testo, composte, semplici)


# ============================================================
# 3. CLI ARGUMENT PARSER
# ============================================================

DISEASE_CHOICES = ["bronchiolite", "otite", "faringite", "bronchite", "laringtrach", "sinusite", "polmonite"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Shallow Learning Model (Primary-care setting NLP Pipeline) - Generalized for Medical Text Classification"
    )
    parser.add_argument("--data_dir", type=str, required=True, help="Path to data directory")
    parser.add_argument("--disease_name", type=str, required=True, choices=DISEASE_CHOICES,
                        help="Target disease name")
    parser.add_argument("--pos_filename", type=str, required=True, help="Filename of positive dataset (.feather or .csv)")
    parser.add_argument("--neg_filename", type=str, required=True, help="Filename of negative/control dataset (.feather or .csv)")
    parser.add_argument("--multi_column", action="store_true",
                        help="Use ColumnTransformer to vectorize 'testo_diag' and 'testo_icd9' in parallel")
    parser.add_argument("--classifier", type=str, default="logistic", choices=["logistic", "linearsvc"],
                        help="Classifier algorithm choice")
    parser.add_argument("--c_param", type=float, default=10.0, help="Regularization parameter C")
    parser.add_argument("--eval_method", type=str, default="kfold", choices=["kfold", "split"],
                        help="Evaluation method: K-Fold Cross-Validation or Train/Test Split")
    parser.add_argument("--stopwords", type=str, default="none", choices=["none", "it"],
                        help="Stopword list passed to the CountVectorizers (default: none, i.e. paper behaviour)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Where to write the .pkl artifact (default: same folder as --data_dir)")
    return parser.parse_args(argv)


def load_stopwords(choice):
    """Resolve --stopwords into a list usable by CountVectorizer (or None)."""
    if choice == "it" and not IT_STOP_WORDS:
        try:
            from nltk.corpus import stopwords  # optional dependency
            return stopwords.words("italian")
        except Exception as exc:  # pragma: no cover - optional path
            print(f"[WARN] Could not load nltk Italian stopwords ({exc}); falling back to no stopwords.")
            return None
    if choice == "none" and not IT_STOP_WORDS:
        return None
    return IT_STOP_WORDS


# ============================================================
# 4. DATA LOADING
# ============================================================

DIAG_COLS = ["diagnosi1", "diagnosi2", "diagnosi3"]
ICD9_COLS = ["diagnosi1_icd9", "diagnosi2_icd9", "diagnosi3_icd9"]
SEP = " ______ "


def read_table(path):
    """Read a dataset file, format chosen per file from its extension."""
    if path.endswith(".feather"):
        return pd.read_feather(path)
    return pd.read_csv(path)


def text_series(df, col):
    """Column as a string Series, missing values -> '' (pandas-version safe)."""
    if col not in df.columns:
        return pd.Series([""] * len(df), index=df.index)
    s = df[col].astype("object")
    return s.where(s.notna(), "").astype(str)


def concat_texts(df, cols):
    """Element-wise concatenation `cols[0] SEP cols[1] SEP ...` (paper behaviour)."""
    parts = [text_series(df, c) for c in cols]
    out = parts[0]
    for p in parts[1:]:
        out = out + SEP + p
    return out


def load_dataset(data_dir, pos_filename, neg_filename, multi_column):
    """Load positive/negative tables, validate columns, normalize ICD-9 codes."""
    pos_path = os.path.join(data_dir, pos_filename)
    neg_path = os.path.join(data_dir, neg_filename)

    df_pos = read_table(pos_path)
    df_neg = read_table(neg_path)

    required = DIAG_COLS + (ICD9_COLS if multi_column else [])
    for name, df in (("positive", df_pos), ("negative", df_neg)):
        missing = [c for c in required if c not in df.columns]
        if missing:
            sys.exit(f"[ERROR] The {name} file has no column(s): {missing}. "
                     f"Required{'' if multi_column else ' for --multi_column'}: {required}.")

    df_pos["label"] = 1
    df_neg["label"] = 0

    # Normalize ICD-9 codes ('466.0' -> '466_0' so each code is one token).
    for df in (df_pos, df_neg):
        for col in ICD9_COLS:
            if col in df.columns:
                df[col] = df[col].apply(process_icd9)
    return df_pos, df_neg


# ============================================================
# 5. MAIN EXECUTION PIPELINE
# ============================================================

def main(argv=None):
    args = parse_args(argv)
    print(f"\n{'=' * 60}")
    print(f"--- Primary-care setting NLP Pipeline: {args.disease_name.upper()} ---")
    print(f"{'=' * 60}")

    df_pos, df_neg = load_dataset(args.data_dir, args.pos_filename, args.neg_filename, args.multi_column)
    stop_words_param = load_stopwords(args.stopwords)

    # ------------------------------------------------------------
    # Text Preparation & Disease-Specific Preprocessing
    # ------------------------------------------------------------
    # Preprocessing coverage (unchanged vs the paper, documented here):
    #   multi_column : 'otite' only (applied to 'testo_diag')
    #   single text  : 'faringite', 'bronchite', 'laringtrach', 'sinusite'
    #                  ('otite', 'bronchiolite', 'polmonite' use raw text)
    if args.multi_column:
        print("[INFO] Feature Architecture: Multi-Column ('testo_diag' and 'testo_icd9' processed separately)")
        for df in (df_pos, df_neg):
            df["testo_diag"] = concat_texts(df, DIAG_COLS)
            df["testo_icd9"] = concat_texts(df, ICD9_COLS)

        selected_cols = ["testo_diag", "testo_icd9", "label"]
        merged_df = pd.concat([df_pos[selected_cols], df_neg[selected_cols]], ignore_index=True)

        if args.disease_name == "otite":
            merged_df["testo_diag"] = merged_df["testo_diag"].apply(preprocess_otite)

    else:
        print("[INFO] Feature Architecture: Single Concatenated Text ('testo')")
        for df in (df_pos, df_neg):
            # Byte-identical to the original paper concatenation:
            # diagnosi1..3, then diagnosi*_icd9 1..3 (missing -> ''), then motivo.
            cols = list(DIAG_COLS) + list(ICD9_COLS)
            if "motivo" in df.columns:
                cols.append("motivo")
            df["testo"] = concat_texts(df, cols)

        merged_df = pd.concat([df_pos, df_neg], ignore_index=True)
        # Fill missing values in text-like columns only (numeric NaNs are unused
        # by the pipeline; blanket fillna('') warns from pandas 3 onwards).
        text_cols = [c for c in merged_df.columns if not pd.api.types.is_numeric_dtype(merged_df[c])]
        merged_df[text_cols] = merged_df[text_cols].fillna("")

        if args.disease_name == "faringite":
            merged_df["testo"] = merged_df["testo"].apply(preprocess_faringite)
        elif args.disease_name == "bronchite":
            merged_df["testo"] = merged_df["testo"].apply(preprocess_bronchite)
        elif args.disease_name in ["laringtrach", "sinusite"]:
            merged_df["testo"] = merged_df["testo"].apply(lambda x: preprocess_laringite_sinusite(x, disease_type=args.disease_name))

    # ------------------------------------------------------------
    # Pipeline Architecture & Model Definition
    # ------------------------------------------------------------
    clf = LogisticRegression(C=args.c_param) if args.classifier == "logistic" else LinearSVC(C=args.c_param, max_iter=10000)

    if args.multi_column:
        pipe_diag = Pipeline([("cv_diag", CountVectorizer(stop_words=stop_words_param, min_df=2, ngram_range=(1, 1)))])
        pipe_icd9 = Pipeline([("cv_icd9", CountVectorizer(stop_words=stop_words_param, min_df=2, ngram_range=(1, 1)))])

        preprocessor = ColumnTransformer(
            transformers=[
                ("text_diag", pipe_diag, "testo_diag"),
                ("text_icd9", pipe_icd9, "testo_icd9"),
            ]
        )
        full_pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    else:
        full_pipeline = Pipeline([
            ("vectorizer", CountVectorizer(stop_words=stop_words_param, min_df=2, max_df=0.5, ngram_range=(1, 1))),
            ("classifier", clf),
        ])

    # ------------------------------------------------------------
    # Model Training & Evaluation
    # ------------------------------------------------------------
    merged_df2 = merged_df.copy()

    if args.eval_method == "kfold":
        print("[INFO] Executing evaluation: 5-Fold Stratified Cross-Validation")
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        merged_df2["pred"] = 0

        X_cols = ["testo_diag", "testo_icd9"] if args.multi_column else "testo"

        for train_index, test_index in kf.split(merged_df2, merged_df2["label"]):
            X_train = merged_df2.loc[train_index, X_cols]
            X_test = merged_df2.loc[test_index, X_cols]
            y_train = merged_df2.loc[train_index, "label"].astype(int)

            full_pipeline.fit(X_train, y_train)
            merged_df2.loc[test_index, "pred"] = full_pipeline.predict(X_test)

        # Refit model on whole dataset for export artifact
        print("[INFO] Fitting final model artifact on the full dataset...")
        full_pipeline.fit(merged_df2[X_cols], merged_df2["label"].astype(int))

        report = classification_report(merged_df2["label"], merged_df2["pred"])
        print("\nConfusion Matrix (out-of-fold):")
        print(confusion_matrix(merged_df2["label"], merged_df2["pred"]))

    else:
        print("[INFO] Executing evaluation: Train/Test Split (70/30)")
        X_data = merged_df2[["testo_diag", "testo_icd9"]] if args.multi_column else merged_df2["testo"]

        X_train, X_test, y_train, y_test = train_test_split(
            X_data, merged_df2["label"].astype(int),
            test_size=0.3, random_state=42, stratify=merged_df2["label"].astype(int),
        )

        full_pipeline.fit(X_train, y_train)
        y_pred = full_pipeline.predict(X_test)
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
    fn_pkl = dtn.strftime("%Y_%m_%dT%H_%M_%SZ___") + f"{args.disease_name}_primary_care.pkl"
    out_dir = args.output_dir or args.data_dir
    os.makedirs(out_dir, exist_ok=True)
    pkl_full_path = os.path.join(out_dir, fn_pkl)

    metadata = {
        "clsfPipe": full_pipeline,
        "classification_report": report,
        "datetime": dtn.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "subject": args.disease_name,
        "source": "pedianet",
        "cli_args": vars(args),
        "versions": {
            "python": sys.version.split()[0],
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }

    with open(pkl_full_path, "wb") as f:
        pickle.dump(metadata, f)
    print(f"[INFO] Model artifact successfully saved to: {pkl_full_path}\n")
    return metadata


if __name__ == "__main__":
    main()
