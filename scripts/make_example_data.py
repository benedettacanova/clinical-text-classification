#!/usr/bin/env python3
"""Generate the SYNTHETIC example datasets in ``data/example/``.

Everything here is machine-made placeholder text (fixed random seed):
no real patient, no real clinician, no real record appears anywhere.
The files exist so that users and CI can smoke-test both pipelines
without access to the (protected, non-distributable) real datasets.

Usage:  python scripts/make_example_data.py
"""

import csv
import os
import random

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "example")

# ---------------------------------------------------------------------------
# Hospital-based setting: discharge summaries (columns: guiddocumento, testo)
# ---------------------------------------------------------------------------
POS_INTRO = [
    "Si dimette in data odierna, ricoverata in data {data} presso il nostro reparto per",
    "Dimettiamo in data odierna, ricoverata dalla sera del {data} per",
    "Si ricovera per {quadro} in paziente con",
]
POS_DIAG = [
    "bronchiolite acuta da RSV. Quadro di distress respiratorio con bisogno di ossigenoterapia, risolto in sesta giornata.",
    "bronchiolite. Torpore alimentare e tosse grassa; apirexia dalla terza giornata, dimessa in buone condizioni generali.",
    "bronchiolite virale. Ecografia polmonare con addensamenti subpleurici, miglioramento clinico progressivo in ossigenoterapia.",
]
POS_TAIL = [
    "Controllo pneumologico dopo 30 giorni. Profilassi con palivizumab da valutare.",
    "Si consiglia lavaggio nasale e controllo ambulatoriale tra due settimane.",
    "Spetta al pediatra curante il follow-up. Genitori istruiti sui segnali di allarme.",
]
NEG_TEMPLATES = [
    "Diagnosi di dimissione: gastroenterite acuta. Disidratazione lieve, reidratazione orale ben tollerata. {tail}",
    "Diagnosi: crisi febbrili semplici. Indagini negative, dimesso apiretico. {tail}",
    "Conclusioni diagnostiche: pielonefrite a Escherichia coli. Terapia endovenosa efficace, urinocoltura di controllo negativa. {tail}",
    "Diagnosi di dimissione: crisi asmatiche in atopico. Broncodilatazione efficace, ossigenazione normalizzata. {tail}",
    "Si pone pertanto la seguente diagnosi: convulsione febbrile semplice. EEG ed esami ematici non alterati. {tail}",
    "Relazione Medica: varicella con sovrainfezione batterica della cute, trattata con antibiotico per via orale. {tail}",
    "DIAGNOSI CONCLUSIVA: otite media acuta bilateralis risolta con terapia antibiotica. {tail}",
    "Diagnosi: stenosi laringea in corso di laringite, trattata con cortisone per via nebulizzata. {tail}",
]
NEG_TAIL = [
    "Controllo fra dieci giorni dal pediatra.",
    "Proseguire terapia domiciliare indicata in lettera.",
    "Ambulatorio di pronto soccorso se peggioramento clinico.",
]

# ---------------------------------------------------------------------------
# Primary-care setting: records (columns: guidpaziente, diagnosi1..3, diagnosi1..3_icd9, motivo)
# ---------------------------------------------------------------------------
POS_OUT = [
    ("bronchiolite", "466.0", "", "", "", "", "difficolta respiratoria e tosse"),
    ("bronchiolite", "466.0", "tosse", "786.2", "", "", "fed 3 giorni e respiro affannoso"),
    ("bronchiolite acuta", "466.0", "fed", "780.6", "", "", "ridotto introito alimentare"),
    ("bronchiolite", "466.0", "otite media acuta", "381.0", "", "", "tosse e irritabilita"),
    ("bronchiolite in prematuro", "466.0", "", "", "", "", "saturazione 92 per cento"),
]
NEG_OUT = [
    ("faringite acuta", "462", "", "", "", "", "mal di gola da due giorni"),
    ("otite media acuta", "382.0", "", "", "", "", "otalgia destra"),
    ("gastroenterite", "009.0", "", "", "", "", "vomito e diarrea"),
    ("crisi febbrili", "780.3", "", "", "", "", "fed 39.5 e crisi convulsiva breve"),
    ("rinite acuta", "461.0", "congiuntivite", "372.0", "", "", "naso che cola e occhio rosso"),
    ("broncospasmo", "786.0", "", "", "", "", "sibili espiratori in bambino atopico"),
    ("pielonefrite acuta", "590.80", "", "", "", "", "fed elevata e bruciore minzionale"),
    ("varicella", "052.9", "", "", "", "", "essantema vescicolare diffuso"),
    ("tonsillite pseudomembranosa", "463", "", "", "", "", "placche tonsillari e odinofagia"),
    ("laringite acuta", "464.00", "", "", "", "", "voce roca e tosse abbaiante"),
]


def fake_guid(rng, prefix):
    hexa = "0123456789ABCDEF"
    return prefix + "".join(rng.choice(hexa) for _ in range(24))


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"[OK] {path}: {len(rows)} righe")


def main():
    rng = random.Random(20261117)
    os.makedirs(OUT_DIR, exist_ok=True)

    # -- hospital-based setting
    pos_rows, neg_rows = [], []
    for i in range(60):
        data = f"{rng.randint(1,28):02d}/{rng.randint(1,12):02d}/{rng.choice(['24','25'])}"
        testo = (rng.choice(POS_INTRO).format(data=data, quadro="quadro di distress respiratorio")
                 + " " + rng.choice(POS_DIAG) + " " + rng.choice(POS_TAIL))
        pos_rows.append([fake_guid(rng, "FAKEPZ"), testo])
    for i in range(60):
        testo = rng.choice(NEG_TEMPLATES).format(tail=rng.choice(NEG_TAIL))
        neg_rows.append([fake_guid(rng, "FAKEPZ"), testo])
    write_csv(os.path.join(OUT_DIR, "hospital_based_pos.csv"), ["guiddocumento", "testo"], pos_rows)
    write_csv(os.path.join(OUT_DIR, "hospital_based_neg.csv"), ["guiddocumento", "testo"], neg_rows)

    # -- primary-care setting (also carries *_icd9 columns so --multi_column works)
    header = ["guidpaziente",
              "diagnosi1", "diagnosi1_icd9",
              "diagnosi2", "diagnosi2_icd9",
              "diagnosi3", "diagnosi3_icd9",
              "motivo"]
    pos_rows = []
    for i in range(60):
        d1, c1, d2, c2, d3, c3, motivo = POS_OUT[i % len(POS_OUT)]
        pos_rows.append([fake_guid(rng, "FAKEPZ"), d1, c1, d2, c2, d3, c3, motivo])
    neg_rows = []
    for i in range(60):
        d1, c1, d2, c2, d3, c3, motivo = NEG_OUT[i % len(NEG_OUT)]
        neg_rows.append([fake_guid(rng, "FAKEPZ"), d1, c1, d2, c2, d3, c3, motivo])
    write_csv(os.path.join(OUT_DIR, "primary_care_pos.csv"), header, pos_rows)
    write_csv(os.path.join(OUT_DIR, "primary_care_neg.csv"), header, neg_rows)


if __name__ == "__main__":
    main()
