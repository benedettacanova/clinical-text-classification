"""Unit tests for the primary-care setting disease-specific preprocessing."""

from primary_care_pipeline import (
    preprocess_bronchite,
    preprocess_faringite,
    preprocess_laringite_sinusite,
    preprocess_otite,
    process_icd9,
)


# --------------------------- preprocess_otite ---------------------------

def test_otite_isolates_standalone_keywords():
    out = preprocess_otite("sospetta OMA bilaterale")
    assert " OMA " in f" {out} "
    assert out.split() == ["sospetta", "OMA", "bilaterale"]


def test_otite_keeps_carcinoma_intact():
    # Regression test: 'oma' used to be matched without word boundaries,
    # shredding every -oma word into "... oma".
    assert preprocess_otite("nodulo in sospetto carcinoma") == "nodulo in sospetto carcinoma"


def test_otite_keeps_parotite_intact():
    assert preprocess_otite("parotite bilaterale") == "parotite bilaterale"


def test_otite_isolates_omar():
    out = preprocess_otite("ricorrenti OMAR stagionali")
    assert "OMAR" in out.split()


def test_otite_otite_with_punctuation():
    out = preprocess_otite("otite, da confermare")
    assert out.split()[0] == "otite"


# -------------------------- preprocess_faringite ------------------------

def test_faringite_pads_simple_keyword():
    assert preprocess_faringite("faringite acuta").split()[:2] == ["faringite", "acuta"]


def test_faringite_protects_compound():
    out = preprocess_faringite("faringotonsillite virale")
    toks = out.split()
    assert "faringotonsillite" in toks
    assert "faringite" not in toks and "tonsillite" not in toks


def test_faringite_keeps_mal_intact_in_unrelated_words():
    # Regression test: 'mal' used to be padded without boundaries
    # ('malformazione' -> 'mal formazione').
    out = preprocess_faringite("cardiopatia con malformazione")
    assert "malformazione" in out.split()


def test_faringite_pads_standalone_mal():
    out = preprocess_faringite("sintomi: mal di gola")
    assert "mal" in out.split()


# -------------------------- preprocess_bronchite ------------------------

def test_bronchite_detaches_digit_prefix():
    out = preprocess_bronchite("episodio 2bronchite spasmodica")
    assert "2 bronchite" in out


def test_bronchite_plain_text_unchanged_words():
    out = preprocess_bronchite("bronchite asmatiforme in terapia")
    assert "bronchite" in out.split()


# ---------------------- preprocess_laringite_sinusite -------------------

def test_sinusite_protects_rhinosinusitis():
    out = preprocess_laringite_sinusite("rinosinusite batterica", "sinusite")
    assert "rinosinusite" in out.split()


def test_sinusite_isolates_plain_sinusitis():
    out = preprocess_laringite_sinusite("sinusite mascellare sx", "sinusite")
    assert "sinusite" in out.split()


def test_laringtrach_protects_compounds():
    out = preprocess_laringite_sinusite("laringotracheite acuta", "laringtrach")
    toks = out.split()
    assert "laringotracheite" in toks
    assert "tracheite" not in toks


def test_unknown_disease_returns_text():
    assert preprocess_laringite_sinusite("testo qualunque", "bronchiolite") == "testo qualunque"


# ------------------------------ process_icd9 -----------------------------

def test_process_icd9_underscore():
    assert process_icd9("466.0") == "466_0"
    assert process_icd9("008.60") == "008_60"

