import numpy as np

from src.components.clinical import (
    DosePlausibility,
    clean_transcription,
    corrupt_dose,
    find_doses,
    informativeness,
    split_sentences,
    typo_noise,
)


def test_clean_and_split_removes_export_artifacts_and_headers():
    raw = ("PREOPERATIVE DIAGNOSIS: , Morbid obesity in this patient. ,PROCEDURE:,  "
           "Laparoscopic gastric bypass was done.")
    assert ": ," not in clean_transcription(raw)
    sents = split_sentences(raw, 10, 200)
    assert sents == ["Morbid obesity in this patient.", "Laparoscopic gastric bypass was done."]


def test_find_doses_parses_value_unit_and_previous_word():
    d = find_doses("Crestor 20 mg p.o. daily and PA pressure 36 mmHg.")
    assert [(x.prev, x.value, x.unit) for x in d] == [("crestor", 20.0, "mg"), ("pressure", 36.0, "mmhg")]


def test_corrupt_dose_changes_only_the_dose():
    rng = np.random.default_rng(0)
    text = "She takes lisinopril 10 mg daily."
    for _ in range(20):
        bad = corrupt_dose(text, rng)
        assert bad != text and bad.startswith("She takes lisinopril ") and bad.endswith(" daily.")
    assert corrupt_dose("No numbers here at all.", rng) is None


def test_dose_plausibility_flags_tenfold_errors():
    train = [f"lisinopril {v} mg daily." for v in (5, 10, 10, 20, 20, 40)] * 3
    dp = DosePlausibility().fit(train)
    ok = dp.features("lisinopril 10 mg daily.")
    bad = dp.features("lisinopril 400 mg daily.")
    swapped = dp.features("lisinopril 10 mcg daily.")
    assert bad["dose_max_absz"] > ok["dose_max_absz"] + 2
    assert swapped["dose_unit_unseen"] == 1.0 and ok["dose_unit_unseen"] == 0.0


def test_typo_noise_always_changes_text_and_informativeness_in_range():
    rng = np.random.default_rng(1)
    s = "The patient tolerated the procedure well."
    assert typo_noise(s, rng, 0.0) != s
    assert 0.0 <= informativeness(s) <= 1.0
    assert informativeness("Amoxicillin 500 mg three times daily for streptococcal pharyngitis") > informativeness(s)
