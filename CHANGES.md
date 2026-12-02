# Changes vs. the original paper code

This release repackages the original `code_for_paper.ipynb` notebooks into
runnable scripts. The **model behaviour is unchanged** (identical diagnosis
phrase lists, parameter distributions, vectorizer settings, seeds, evaluation
loops), except for the deliberate fixes marked ⚠️ below, which can change
predictions on inputs that exercise the bug. Everything else is packaging or
defensive (same results on valid data).

## Packaging (no behaviour impact)

1. **Notebooks → scripts.** The code moved from `code_for_paper.ipynb` to
   `hospital_based/hospital_based_pipeline.py` and `primary_care/primary_care_pipeline.py`,
   matching the filenames already promised by the READMEs. (The notebooks
   could not actually run as notebooks: `argparse` reads the kernel's
   `sys.argv` and exits. `notebooks/example_run.ipynb` now provides a working
   notebook entry point on synthetic data.)
2. Single repository: `LICENSE`, `CONTRIBUTING.md`, `requirements.txt`,
   `.gitignore` hoisted to the root; `LICENSE.txt` renamed `LICENSE`
   (content unchanged, MIT, © 2026 Benedetta Canova).
3. New: synthetic example data (`data/example/` + `scripts/make_example_data.py`),
   unit tests, GitHub Actions CI, `CITATION.cff`.
4. READMEs rewritten: removed stray generation artifacts (`[cite: N]` tags),
   documented actual keyword behaviour, preprocessing coverage and the
   ICD-9 circularity caveat.
5. `CONTRIBUTING.md`: fixed a broken markdown link inside a `bash` block;
   added the data/artifact policy and test instructions.

## Terminology rebrand

22. **Renamed the two settings and all their files.** `outpatient/` ->
    `primary_care/` and `inpatient/` -> `hospital_based/` (pipeline modules,
    example datasets and test files renamed accordingly, e.g.
    `primary_care_pipeline.py`, `hospital_based_pos.csv`). All docs, CLI help,
    printed output and saved artifact metadata use the new terminology:
    *primary-care setting* for the outpatient pipeline and *hospital-based
    setting* for the inpatient pipeline. The `.pkl` artifact suffix changed
    accordingly (`{disease_name}_primary_care.pkl` /
    `{disease_name}_hospital_based.pkl`).

## Primary-care setting

6. ⚠️ **`preprocess_otite`: word-boundary matching.** The `oma` keyword
   previously matched inside longer words (`carcinoma` → `carcin oma`),
   injecting spurious `oma` tokens. Keywords must now start at a word
   boundary; the old exception list (`omero`, `parotite`) became unnecessary.
   Same behaviour for genuinely standalone `OMA`/`OMAR`/`otite` occurrences.
7. ⚠️ **`preprocess_faringite` / compound padding: word boundaries.** `mal`
   used to be padded inside unrelated words (`malformazione` →
   `mal formazione`); it now matches as a whole word only.
8. **`OME` discrepancy documented, behaviour unchanged.** Some project
   documentation states the otitis preprocessing isolates `OMA`, `OME`,
   `OMAR`; the released pipeline never contained `ome`. The keyword list
   reproduces the released behaviour and carries an inline comment: add
   `'ome'` only if you knowingly want a new model variant.
9. Removed the unreachable `'tonsillite'` branch (not a CLI choice) and the
   typo'd placeholder key `rinusinusite` (deduplicated, never matched
   differently in practice). No behaviour change.
10. ⚠️ **LinearSVC `max_iter=10000`** (was scikit-learn's default 1000):
    avoids under-converged fits at high `C`; identical solutions when the
    default already converged.
11. **Explicit column validation** (`diagnosi1..3` always; `*_icd9` also in
    `--multi_column` mode) with a clear error, replacing fragile
    `df.get(col, '')` chains that crashed opaquely on missing columns.
12. **Per-file format detection** from each file's own extension. Before,
    the positive file's extension was applied to both files, silently
    misreading e.g. a `.csv` negative next to a `.feather` positive.

## Hospital-based setting

13. **Explicit column validation** (`testo` required; `guiddocumento` carried
    along when present in *both* files) replacing an `available_cols`
    comprehension that raised opaque `KeyError`s on mismatched files.
14. **NaN-safe `extract_diagnosis_context`** (`str()` coercion and slicing on
    the same value); unchanged for text input.
15. ⚠️ None on valid data: NaN filling now targets the `testo` column instead
    of `fillna('', inplace=True)` over the whole frame.

## Both pipelines

16. **Timestamps are UTC** in artifact filenames/metadata (the `Z` suffix
    previously labelled *local* time as UTC).
17. **Richer artifact metadata**: full CLI args + python/scikit-learn/pandas/
    numpy(/scipy) versions, for reproducibility.
18. `kfold` mode now also prints the confusion matrix (previously only in
    `split` mode).
19. New options with defaults reproducing the original behaviour exactly:
    `--stopwords none|it` (stopwords were always off; the Italian list needs
    optional `nltk`) and `--output_dir` (defaults to `--data_dir`).
20. `requirements.txt`: removed `torch` / `transformers` (imported nowhere;
    leftover from earlier BERT-era experiments); added `numpy` and `scipy`
    (direct imports); raised the lower bound to `scikit-learn>=1.1`
    (`log_loss` criterion).

## .gitignore

21. Added `*.pkl`, `*.joblib` (saved models embed the vocabulary fitted on
    protected clinical text — they must never be committed),
    `.ipynb_checkpoints/`, and the `!data/example/*.csv` exception for the
    committed synthetic examples.
