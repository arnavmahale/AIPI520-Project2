import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Use the original “model-ready” dataset, not the cleaned one
RAW_PATH = os.path.join("data", "phase4_model_ready.csv")
RANDOM_STATE = 42

YES_NO_COLS = [
    "healthy_volunteers",
    "has_dmc",
    "is_fda_regulated_drug",
    "is_fda_regulated_device",
]


# ---------------- helper functions ---------------- #

def yes_no_to_binary(val) -> int:
    """Convert Yes/No/NaN-like values to 1/0."""
    if pd.isna(val):
        return 0
    s = str(val).strip().lower()
    if s in ["yes", "y", "true", "1"]:
        return 1
    if s in ["no", "n", "false", "0"]:
        return 0
    return 0


def infer_sponsor_type(sponsor: str) -> str:
    """Rough heuristic for sponsor categories."""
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


def parse_year(date_str):
    """Parse a date string into a year (float)."""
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


def build_preprocessor(feature_cols):
    """ColumnTransformer that scales numeric + one-hot encodes categorical."""
    numeric_features = [
        "enrollment",
        "num_conditions",
        "num_interventions",
        "num_arm_groups",
        "num_outcomes",
        "start_year",
        "completion_year",
        "duration_years",
        "healthy_volunteers_bin",
        "has_dmc_bin",
        "is_fda_regulated_drug_bin",
        "is_fda_regulated_device_bin",
    ]

    categorical_features = [
        "study_type",
        "gender",
        "sponsor_type",
    ]

    numeric_features = [f for f in numeric_features if f in feature_cols]
    categorical_features = [f for f in categorical_features if f in feature_cols]

    num_tf = Pipeline(steps=[("scaler", StandardScaler())])
    cat_tf = Pipeline(steps=[("onehot", OneHotEncoder(handle_unknown="ignore"))])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_tf, numeric_features),
            ("cat", cat_tf, categorical_features),
        ]
    )

    return preprocessor


def build_model(preprocessor):
    """Random Forest wrapped in a Pipeline."""
    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", clf),
        ]
    )
    return model


def compute_permutation_importance(model, X, y, metric=roc_auc_score,
                                   n_repeats=10, random_state=RANDOM_STATE):
    """
    Simple permutation importance at the original feature level:
    shuffle each column and see how much ROC-AUC drops.
    """
    rng = np.random.RandomState(random_state)

    y_proba = model.predict_proba(X)[:, 1]
    baseline = metric(y, y_proba)

    importances = {}
    for col in X.columns:
        scores = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[col] = X_perm[col].sample(
                frac=1.0,
                replace=False,
                random_state=rng.randint(0, 10_000),
            ).values
            y_proba_perm = model.predict_proba(X_perm)[:, 1]
            score_perm = metric(y, y_proba_perm)
            scores.append(score_perm)

        importances[col] = baseline - np.mean(scores)

    return baseline, importances


def plot_importances(importances, top_k=15):
    """Horizontal bar plot of permutation importances."""
    items = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    features, values = zip(*items)
    features = features[:top_k]
    values = values[:top_k]

    plt.figure(figsize=(8, 0.4 * len(features) + 2))
    y_pos = np.arange(len(features))
    plt.barh(y_pos, values)
    plt.yticks(y_pos, features)
    plt.xlabel("Permutation Importance (Δ ROC-AUC)")
    plt.title("Feature Importance (Random Forest)")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()


# ---------------- main ---------------- #

def main():
    print(f"Loading raw/engineered data from {RAW_PATH}")
    df = pd.read_csv(RAW_PATH)

    # Ensure label is present & numeric
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)

    # Yes/No -> binary
    for col in YES_NO_COLS:
        if col in df.columns:
            df[col + "_bin"] = df[col].apply(yes_no_to_binary)

    # Numeric casts
    for col in ["enrollment", "num_conditions", "num_interventions",
                "num_arm_groups", "num_outcomes"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Impute enrollment with median
    if "enrollment" in df.columns:
        df["enrollment"] = df["enrollment"].fillna(df["enrollment"].median())

    # Time features
    df["start_year"] = df["start_date"].apply(parse_year)
    df["completion_year"] = df["completion_date"].apply(parse_year)
    df["completion_year"] = df["completion_year"].fillna(df["start_year"])

    for col in ["start_year", "completion_year"]:
        df[col] = df[col].fillna(df[col].median())

    df["duration_years"] = df["completion_year"] - df["start_year"]
    df["duration_years"] = df["duration_years"].fillna(df["duration_years"].median())

    # Sponsor type
    df["sponsor_type"] = df["sponsor"].apply(infer_sponsor_type)

    # Strip whitespace for categoricals (fixed with .str.strip())
    for col in ["study_type", "gender", "sponsor_type"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Candidate feature set: include everything meaningful
    feature_cols = [
        "enrollment",
        "num_conditions",
        "num_interventions",
        "num_arm_groups",
        "num_outcomes",
        "start_year",
        "completion_year",
        "duration_years",
        "healthy_volunteers_bin",
        "has_dmc_bin",
        "is_fda_regulated_drug_bin",
        "is_fda_regulated_device_bin",
        "study_type",
        "gender",
        "sponsor_type",
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    preprocessor = build_preprocessor(feature_cols)
    model = build_model(preprocessor)

    print("Fitting Random Forest on all candidate features...")
    model.fit(X_train, y_train)

    y_proba_test = model.predict_proba(X_test)[:, 1]
    auc_test = roc_auc_score(y_test, y_proba_test)
    print(f"\nBaseline ROC-AUC on test set: {auc_test:.3f}")

    print("\nComputing permutation importances on test set...")
    baseline, importances = compute_permutation_importance(
        model, X_test, y_test, metric=roc_auc_score, n_repeats=10
    )

    print(f"Baseline ROC-AUC used for permutation: {baseline:.3f}\n")
    print("Feature importances (Δ ROC-AUC, higher = more important):")
    for feat, imp in sorted(importances.items(), key=lambda x: x[1], reverse=True):
        print(f"{feat:30s} {imp:.4f}")

    plot_importances(importances, top_k=15)


if __name__ == "__main__":
    main()
