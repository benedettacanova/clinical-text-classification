"""Unit tests for the hospital-based setting regex extractor and data loading."""

import pytest

from hospital_based_pipeline import ExtractSubPhrases, extract_diagnosis_context, load_dataset


def test_extracts_window_after_diagnosis_keyword():
    text = ("Referto di degenza. Diagnosi di dimissione: bronchiolite acuta, "
            "risolta in sesta giornata. Controllo tra 30 giorni.")
    out = extract_diagnosis_context(text, [r"Diagnosi di dimissione"])
    assert out.startswith("Diagnosi di dimissione")
    assert "bronchiolite" in out


def test_only_first_matching_phrase_is_used():
    text = "Si ricovera per febbre alta. DIAGNOSI CONCLUSIVA: otite media acuta."
    out = extract_diagnosis_context(text, [r"Si ricovera per", r"DIAGNOSI CONCLUSIVA"])
    # First phrase in the list wins (original semantics, kept on purpose).
    assert out.startswith("Si ricovera per")


def test_no_match_returns_empty():
    assert extract_diagnosis_context("nessuna parola chiave qui", [r"Diagnosi"]) == ""


def test_empty_and_none_are_safe():
    assert extract_diagnosis_context("", [r"Diagnosi"]) == ""
    assert extract_diagnosis_context(None, [r"Diagnosi"]) == ""


def test_nan_is_safe():
    # Regression test: slicing a float (raw NaN) used to raise TypeError.
    out = extract_diagnosis_context(float("nan"), [r"Diagnosi"])
    assert out == ""
    assert isinstance(out, str)


def test_window_is_bounded_by_rwindow():
    text = "Diagnosi: " + "x" * 500
    out = extract_diagnosis_context(text, [r"Diagnosi"], lWindow=0, rWindow=100)
    assert len(out) == len("Diagnosi") + 100


def test_transformer_api():
    tf = ExtractSubPhrases(lWindow=0, rWindow=50)
    assert tf.fit(["whatever"]) is tf
    out = tf.transform(["Diagnosi: gastroenterite", "nessuna chiave"])
    assert isinstance(out, list) and len(out) == 2
    assert "gastroenterite" in out[0]
    assert out[1] == ""


def test_load_dataset_on_example(tmp_path):
    import pandas as pd

    pd.DataFrame({"guiddocumento": ["A", "B", "C", "D"],
                  "testo": ["bronchiolite", "tosse", "fed", "dispnea"]}).to_csv(
        tmp_path / "pos.csv", index=False)
    pd.DataFrame({"guiddocumento": ["E", "F", "G", "H"],
                  "testo": ["otite", "esantema", "vomito", "dermatite"]}).to_csv(
        tmp_path / "neg.csv", index=False)

    merged = load_dataset(str(tmp_path), "pos.csv", "neg.csv")
    assert len(merged) == 8
    assert set(merged["label"]) == {0, 1}
    assert "guiddocumento" in merged.columns


def test_load_dataset_missing_column_fails_clearly(tmp_path):
    import pandas as pd

    pd.DataFrame({"id": [1, 2]}).to_csv(tmp_path / "pos.csv", index=False)
    pd.DataFrame({"testo": ["a", "b"]}).to_csv(tmp_path / "neg.csv", index=False)

    with pytest.raises(SystemExit) as excinfo:
        load_dataset(str(tmp_path), "pos.csv", "neg.csv")
    assert "testo" in str(excinfo.value)
