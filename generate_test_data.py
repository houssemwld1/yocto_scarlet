"""
Generate an independent test set for the vitamin deficiency SVM.

Each synthetic patient is sampled from a clinical profile so the ground-truth
label is grounded in standard thresholds (not just resampled from the training
distribution):

  Healthy              → all nutrients near RDA, serum levels in reference range
  Scurvy               → severe vitamin C deficit + bleeding gums / fatigue
  Night_Blindness      → low vitamin A intake + night-blindness symptom
  Rickets_Osteomalacia → serum 25-OH vitamin D < 20 ng/mL + bone pain / muscle weakness
  Anemia               → low hemoglobin + low B12/folate/iron + pale skin / fatigue

The output CSV has the same column schema as vitamin_def.csv so it can be fed
directly into the trained pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RNG = np.random.default_rng(2026)
N_PER_CLASS = 100  # 500 rows total

GENDERS = ["Male", "Female"]
SMOKING = ["Never", "Former", "Current"]
ALCOHOL = ["None", "Moderate", "Heavy"]
EXERCISE = ["Sedentary", "Light", "Moderate", "Active"]
DIET = ["Omnivore", "Vegetarian", "Vegan", "Pescatarian"]
SUN = ["Low", "Medium", "High"]
INCOME = ["Low", "Medium", "High"]
LATITUDE = ["Low", "Mid", "High"]


def _base_patient() -> dict:
    """A patient with roughly normal values — we then perturb per class."""
    return {
        "age": int(RNG.integers(18, 85)),
        "gender": RNG.choice(GENDERS),
        "bmi": float(np.round(RNG.normal(25, 4), 1)),
        "smoking_status": RNG.choice(SMOKING, p=[0.55, 0.30, 0.15]),
        "alcohol_consumption": RNG.choice(ALCOHOL, p=[0.35, 0.50, 0.15]),
        "exercise_level": RNG.choice(EXERCISE),
        "diet_type": RNG.choice(DIET, p=[0.65, 0.20, 0.05, 0.10]),
        "sun_exposure": RNG.choice(SUN, p=[0.3, 0.4, 0.3]),
        "income_level": RNG.choice(INCOME, p=[0.3, 0.45, 0.25]),
        "latitude_region": RNG.choice(LATITUDE, p=[0.3, 0.4, 0.3]),
        # nutrient intakes: % of RDA, normal ≈ 100
        "vitamin_a_percent_rda": float(np.round(RNG.normal(100, 15), 1)),
        "vitamin_c_percent_rda": float(np.round(RNG.normal(105, 20), 1)),
        "vitamin_d_percent_rda": float(np.round(RNG.normal(95, 20), 2)),
        "vitamin_e_percent_rda": float(np.round(RNG.normal(100, 15), 1)),
        "vitamin_b12_percent_rda": float(np.round(RNG.normal(105, 20), 1)),
        "folate_percent_rda": float(np.round(RNG.normal(100, 20), 1)),
        "calcium_percent_rda": float(np.round(RNG.normal(95, 20), 1)),
        "iron_percent_rda": float(np.round(RNG.normal(100, 15), 1)),
        # clinical labs in normal range
        "hemoglobin_g_dl": float(np.round(RNG.normal(14.0, 0.8), 1)),
        "serum_vitamin_d_ng_ml": float(np.round(RNG.normal(32, 6), 1)),
        "serum_vitamin_b12_pg_ml": float(np.round(RNG.normal(450, 80), 1)),
        "serum_folate_ng_ml": float(np.round(RNG.normal(14, 3), 1)),
        # symptoms
        "symptoms_count": 0,
        "symptoms_list": "None",
        "has_night_blindness": 0,
        "has_fatigue": 0,
        "has_bleeding_gums": 0,
        "has_bone_pain": 0,
        "has_muscle_weakness": 0,
        "has_numbness_tingling": 0,
        "has_memory_problems": 0,
        "has_pale_skin": 0,
        "disease_diagnosis": "Healthy",
        "has_multiple_deficiencies": 0,
    }


def _set_symptoms(p: dict, flags: list[str]) -> None:
    names = {
        "has_night_blindness": "night_blindness",
        "has_fatigue": "fatigue",
        "has_bleeding_gums": "bleeding_gums",
        "has_bone_pain": "bone_pain",
        "has_muscle_weakness": "muscle_weakness",
        "has_numbness_tingling": "numbness_tingling",
        "has_memory_problems": "memory_problems",
        "has_pale_skin": "pale_skin",
    }
    for f in flags:
        p[f] = 1
    p["symptoms_count"] = len(flags)
    p["symptoms_list"] = ";".join(names[f] for f in flags) if flags else "None"


def make_healthy() -> dict:
    return _base_patient()


def make_scurvy() -> dict:
    p = _base_patient()
    p["disease_diagnosis"] = "Scurvy"
    p["vitamin_c_percent_rda"] = float(np.round(RNG.uniform(5, 25), 1))
    p["diet_type"] = RNG.choice(["Omnivore", "Vegan"], p=[0.7, 0.3])
    p["smoking_status"] = RNG.choice(["Former", "Current"], p=[0.3, 0.7])
    flags = ["has_bleeding_gums", "has_fatigue"]
    if RNG.random() < 0.4:
        flags.append("has_muscle_weakness")
    _set_symptoms(p, flags)
    return p


def make_night_blindness() -> dict:
    p = _base_patient()
    p["disease_diagnosis"] = "Night_Blindness"
    p["vitamin_a_percent_rda"] = float(np.round(RNG.uniform(10, 35), 1))
    p["diet_type"] = RNG.choice(["Vegan", "Vegetarian", "Omnivore"], p=[0.4, 0.3, 0.3])
    flags = ["has_night_blindness"]
    if RNG.random() < 0.3:
        flags.append("has_fatigue")
    _set_symptoms(p, flags)
    return p


def make_rickets() -> dict:
    p = _base_patient()
    p["disease_diagnosis"] = "Rickets_Osteomalacia"
    # below the 20 ng/mL clinical deficiency threshold
    p["serum_vitamin_d_ng_ml"] = float(np.round(RNG.uniform(4, 18), 1))
    p["vitamin_d_percent_rda"] = float(np.round(RNG.uniform(10, 45), 2))
    p["sun_exposure"] = RNG.choice(["Low", "Medium"], p=[0.8, 0.2])
    p["latitude_region"] = RNG.choice(["High", "Mid"], p=[0.7, 0.3])
    p["calcium_percent_rda"] = float(np.round(RNG.normal(65, 15), 1))
    flags = ["has_bone_pain", "has_muscle_weakness"]
    if RNG.random() < 0.3:
        flags.append("has_fatigue")
    _set_symptoms(p, flags)
    return p


def make_anemia() -> dict:
    p = _base_patient()
    p["disease_diagnosis"] = "Anemia"
    # pick a driver: B12, folate, or iron — or multiple
    driver = RNG.choice(["b12", "folate", "iron", "mixed"])
    p["hemoglobin_g_dl"] = float(np.round(RNG.uniform(8.0, 11.5), 1))
    p["gender"] = RNG.choice(GENDERS, p=[0.3, 0.7])  # anemia skews female
    flags = ["has_fatigue", "has_pale_skin"]
    if driver in ("b12", "mixed"):
        p["serum_vitamin_b12_pg_ml"] = float(np.round(RNG.uniform(80, 190), 1))
        p["vitamin_b12_percent_rda"] = float(np.round(RNG.uniform(15, 50), 1))
        flags += ["has_numbness_tingling"]
        if RNG.random() < 0.4:
            flags.append("has_memory_problems")
    if driver in ("folate", "mixed"):
        p["serum_folate_ng_ml"] = float(np.round(RNG.uniform(1, 4), 1))
        p["folate_percent_rda"] = float(np.round(RNG.uniform(20, 55), 1))
    if driver in ("iron", "mixed"):
        p["iron_percent_rda"] = float(np.round(RNG.uniform(20, 55), 1))
    _set_symptoms(p, sorted(set(flags)))
    return p


GENERATORS = {
    "Healthy": make_healthy,
    "Scurvy": make_scurvy,
    "Night_Blindness": make_night_blindness,
    "Rickets_Osteomalacia": make_rickets,
    "Anemia": make_anemia,
}

COLUMN_ORDER = [
    "age", "gender", "bmi", "smoking_status", "alcohol_consumption",
    "exercise_level", "diet_type", "sun_exposure", "income_level",
    "latitude_region", "vitamin_a_percent_rda", "vitamin_c_percent_rda",
    "vitamin_d_percent_rda", "vitamin_e_percent_rda", "vitamin_b12_percent_rda",
    "folate_percent_rda", "calcium_percent_rda", "iron_percent_rda",
    "hemoglobin_g_dl", "serum_vitamin_d_ng_ml", "serum_vitamin_b12_pg_ml",
    "serum_folate_ng_ml", "symptoms_count", "symptoms_list",
    "has_night_blindness", "has_fatigue", "has_bleeding_gums", "has_bone_pain",
    "has_muscle_weakness", "has_numbness_tingling", "has_memory_problems",
    "has_pale_skin", "disease_diagnosis", "has_multiple_deficiencies",
]


def generate(n_per_class: int = N_PER_CLASS) -> pd.DataFrame:
    rows = []
    for label, gen in GENERATORS.items():
        for _ in range(n_per_class):
            rows.append(gen())
    df = pd.DataFrame(rows)[COLUMN_ORDER]
    return df.sample(frac=1, random_state=2026).reset_index(drop=True)


if __name__ == "__main__":
    df = generate()
    out = "vitamin_def_test.csv"
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows → {out}")
    print("\nclass distribution:")
    print(df["disease_diagnosis"].value_counts())
