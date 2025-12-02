import json
import os
from itertools import product

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CLEAN_PATH = os.path.join("data", "phase4_clean_model.csv")
MODEL_DIR = "models"
OUTPUT_DIR = "outputs"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.joblib")
METRICS_PATH = os.path.join(OUTPUT_DIR, "metrics.json")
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


def build_preprocessor(feature_cols):
    numeric_features = [
        "enrollment",
        "is_fda_regulated_drug_bin",
        "has_dmc_bin",
        "num_arm_groups",
        "num_outcomes",
        "duration_years",
        "is_fda_regulated_device_bin",
    ]
    categorical_features = ["sponsor_type"]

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


def tune_model(model_name, base_clf, param_grid, preprocessor,
               X_train, y_train, X_val, y_val):
    best_auc = -1.0
    best_params = None
    best_model = None

    keys = list(param_grid.keys())
    vals = list(param_grid.values())

    for combo in product(*vals):
        params = dict(zip(keys, combo))

        pipeline = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("clf", base_clf),
            ]
        )
        pipeline.set_params(**params)
        pipeline.fit(X_train, y_train)

        y_proba = pipeline.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, y_proba)

        if auc > best_auc:
            best_auc = auc
            best_params = params
            best_model = pipeline

    return best_model, best_params, best_auc


def main():
    print(f"Loading cleaned data from {CLEAN_PATH}")
    df = pd.read_csv(CLEAN_PATH)

    feature_cols = [c for c in FEATURE_COLS if c in df.columns]

    X = df[feature_cols]
    y = df["label"]

    # --------------------
    # 80-10-10 SPLIT
    # --------------------

    # 1) First split off 10% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=0.10,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # 2) From the remaining 90%, carve out 10% of total for val
    #    10% total = 1/9 of the 90% temp set
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=1/9,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )

    print(f"Train size: {len(X_train)}, Val size: {len(X_val)}, Test size: {len(X_test)}")

    preprocessor = build_preprocessor(feature_cols)

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_results = {}

    # -------------------------
    #  Logistic Regression
    # -------------------------
    logreg = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    logreg_grid = {
        "clf__C": [0.01, 0.1, 1.0, 10.0],
        "clf__penalty": ["l2"],
        "clf__solver": ["lbfgs"],
    }

    print("\nTuning logistic_regression...")
    lr_best_model, lr_params, lr_val_auc = tune_model(
        "logistic_regression",
        logreg,
        logreg_grid,
        preprocessor,
        X_train, y_train,
        X_val, y_val
    )

    all_results["logistic_regression"] = {
        "best_val_auc": lr_val_auc,
        "best_params": lr_params,
    }

    # -------------------------
    #  Random Forest
    # -------------------------
    rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    rf_grid = {
        "clf__n_estimators": [100, 300, 500],
        "clf__max_depth": [None, 5, 10],
        "clf__min_samples_split": [2, 5],
    }

    print("\nTuning random_forest...")
    rf_best_model, rf_params, rf_val_auc = tune_model(
        "random_forest",
        rf,
        rf_grid,
        preprocessor,
        X_train, y_train,
        X_val, y_val
    )

    all_results["random_forest"] = {
        "best_val_auc": rf_val_auc,
        "best_params": rf_params,
    }

    # -------------------------
    #  Select best model
    # -------------------------
    if rf_val_auc > lr_val_auc:
        best_name = "random_forest"
        best_val_auc = rf_val_auc
        best_params = rf_params
        best_model = rf_best_model
    else:
        best_name = "logistic_regression"
        best_val_auc = lr_val_auc
        best_params = lr_params
        best_model = lr_best_model

    print(f"\nBest model on validation: {best_name} (val AUC={best_val_auc:.3f})")
    print("Best params:", best_params)

    # -------------------------
    #  Retrain on Train + Val
    # -------------------------
    X_train_val = pd.concat([X_train, X_val])
    y_train_val = pd.concat([y_train, y_val])

    # Build fresh model of same type
    if best_name == "random_forest":
        final_clf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    else:
        final_clf = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)

    preprocessor = build_preprocessor(feature_cols)
    final_model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", final_clf),
        ]
    )
    final_model.set_params(**best_params)
    final_model.fit(X_train_val, y_train_val)

    # -------------------------
    #  Final Test Evaluation
    # -------------------------
    y_pred_test = final_model.predict(X_test)
    y_proba_test = final_model.predict_proba(X_test)[:, 1]

    test_acc = accuracy_score(y_test, y_pred_test)
    test_f1 = f1_score(y_test, y_pred_test)
    test_auc = roc_auc_score(y_test, y_proba_test)

    print(f"\nFinal TEST metrics:")
    print(f"  accuracy = {test_acc:.3f}")
    print(f"  f1       = {test_f1:.3f}")
    print(f"  roc_auc  = {test_auc:.3f}")

    # Save artifacts
    all_results["final"] = {
        "best_model": best_name,
        "best_params": best_params,
        "val_auc": best_val_auc,
        "test_accuracy": test_acc,
        "test_f1": test_f1,
        "test_roc_auc": test_auc,
    }

    joblib.dump(final_model, BEST_MODEL_PATH)
    print(f"\nSaved best model to {BEST_MODEL_PATH}")

    with open(METRICS_PATH, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
