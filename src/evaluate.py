import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

CLEAN_PATH = os.path.join("data", "phase4_clean_model.csv")
MODEL_PATH = os.path.join("models", "best_model.joblib")
RANDOM_STATE = 42

FEATURE_COLS = [
    "enrollment",
    "sponsor_type",
    "is_fda_regulated_drug_bin",
    "has_dmc_bin",
    "num_arm_groups",
    "num_outcomes",
    "duration_years",
    "is_fda_regulated_device_bin",
]


def main():
    print(f"Loading cleaned data from {CLEAN_PATH}")
    df = pd.read_csv(CLEAN_PATH)

    feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    X = df[feature_cols]
    y = df["label"]

    # IMPORTANT: reproduce the exact same 80/10/10 split
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=0.10,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print(f"Test set size: {len(X_test)}")

    print(f"Loading model from {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)

    y_pred = model.predict(X_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix:\n", cm)

    fig, ax = plt.subplots()
    im = ax.imshow(cm, cmap="viridis")
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", color="white")

    plt.colorbar(im)
    plt.show()


if __name__ == "__main__":
    main()
