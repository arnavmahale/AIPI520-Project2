import os
import re
from typing import Optional

import numpy as np
import pandas as pd

RAW_PATH = os.path.join("data", "phase4_model_ready.csv")
CLEAN_PATH = os.path.join("data", "phase4_clean_model.csv")

YES_NO_COLS = [
    "healthy_volunteers",
    "has_dmc",
    "is_fda_regulated_drug",
    "is_fda_regulated_device",
]


def yes_no_to_binary(val) -> int:
    if pd.isna(val):
        return 0
    s = str(val).strip().lower()
    if s in ["yes", "y", "true", "1"]:
        return 1
    if s in ["no", "n", "false", "0"]:
        return 0
    return 0


def infer_sponsor_type(sponsor: str) -> str:
    if not isinstance(sponsor, str):
        return "other"

    s = sponsor.lower()

    if "nih" in s or "national institutes of health" in s:
        return "nih_gov"
    if "national cancer institute" in s or "(nci)" in s:
        return "nci"

    academic_keywords = [
        "university", "college", "hospital", "centre", "center",
        "institute", "institutes", "school", "medical center",
        "clinic", "foundation",
    ]
    if any(k in s for k in academic_keywords):
        return "academic"

    industry_keywords = [
        "inc", "llc", "ltd", "gmbh", "sa", "ag", "pharma",
        "therapeutics", "pharmaceutical", "biosciences",
        "biotech", "laboratories", "industries",
    ]
    if any(k in s for k in industry_keywords):
        return "industry"

    return "other"


def parse_year(date_str) -> Optional[float]:
    if pd.isna(date_str):
        return None

    dt = pd.to_datetime(date_str, errors="coerce")
    if pd.notna(dt):
        return float(dt.year)

    s = str(date_str)
    m = re.search(r"(19|20)\d{2}", s)
    if m:
        return float(m.group(0))
    return None


def clean_and_engineer(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)

    # Yes/No binaries
    for col in YES_NO_COLS:
        if col in df.columns:
            df[col + "_bin"] = df[col].apply(yes_no_to_binary)
        else:
            df[col + "_bin"] = 0

    # Enrollment + counts
    for col in ["enrollment", "num_conditions", "num_interventions",
                "num_arm_groups", "num_outcomes"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    if "enrollment" in df.columns:
        df["enrollment"] = df["enrollment"].fillna(df["enrollment"].median())
    for col in ["num_conditions", "num_interventions",
                "num_arm_groups", "num_outcomes"]:
        df[col] = df[col].fillna(0).astype(int)

    # Time features
    df["start_year"] = df["start_date"].apply(parse_year)
    df["completion_year"] = df["completion_date"].apply(parse_year)
    df["completion_year"] = df["completion_year"].fillna(df["start_year"])

    for col in ["start_year", "completion_year"]:
        df[col] = df[col].fillna(df[col].median())

    df["duration_years"] = df["completion_year"] - df["start_year"]
    df["duration_years"] = df["duration_years"].fillna(
        df["duration_years"].median()
    )

    # Sponsor type
    df["sponsor_type"] = df["sponsor"].apply(infer_sponsor_type)
    df["sponsor_type"] = df["sponsor_type"].astype(str).str.strip()

    # Final feature set: top 8 by permutation importance
    feature_cols = [
        "enrollment",
        "sponsor_type",
        "is_fda_regulated_drug_bin",
        "has_dmc_bin",
        "num_arm_groups",
        "num_outcomes",
        "duration_years",
        "is_fda_regulated_device_bin",
    ]

    base_cols = []
    if "nctid" in df.columns:
        base_cols.append("nctid")
    base_cols.append("label")

    df_clean = df[base_cols + feature_cols].copy()
    return df_clean, feature_cols


def main():
    print(f"Loading raw data from {RAW_PATH}")
    df = pd.read_csv(RAW_PATH)

    df_clean, feature_cols = clean_and_engineer(df)

    os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)
    df_clean.to_csv(CLEAN_PATH, index=False)

    print(f"Saved cleaned data to {CLEAN_PATH}")
    print("Cleaned shape:", df_clean.shape)
    print("\nFinal feature columns used for modeling:")
    for c in feature_cols:
        print(" -", c)


if __name__ == "__main__":
    main()
