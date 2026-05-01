import sys
import os

sys.path.insert(
    0, 
    os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
)


import numpy as np
import pandas as pd
from sklearn.model_selection import (
    StratifiedKFold, GridSearchCV, train_test_split
)
from sklearn.metrics import (
    classification_report, precision_recall_curve,
    average_precision_score, roc_auc_score, 
    precision_score, recall_score, accuracy_score, f1_score
)
from xgboost import XGBClassifier 

import kagglehub
from kagglehub import KaggleDatasetAdapter


from src.model.preprocess import (
    build_preprocessing_pipeline,
)
from src.model.mlflow_utils import setup_mlflow, mlflow_run





"""
Dataset setup
"""
def load_data() -> pd.DataFrame:
    df = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        "mlg-ulb/creditcardfraud",
        "creditcard.csv"
    )
    return df


def save_test_data(X_test):
    TEST_SET_PATH = os.environ["TEST_SET_PATH"]

    os.makedirs(os.path.dirname(TEST_SET_PATH), exist_ok=True)
    test_df = X_test.copy()
    test_df.to_csv(TEST_SET_PATH, index=False)
    print(f"Saved test set ({len(test_df)} rows) to {TEST_SET_PATH}")


"""
Training, hyperparam tuning and evaluation
"""
def evaluate(y_pred, y_test, y_score):
    """
    Evaluates the predictions of the model agains the true y_test results
    """
    print("\n── Test-set report ──")
    print(classification_report(y_test, y_pred, target_names=["No", "Yes"]))
    print(f"ROC-AUC : {roc_auc_score(y_test, y_score):.4f}")
    print(f"Avg PR  : {average_precision_score(y_test, y_score):.4f}")


def tune(X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    param_grid = {
        "classifier__max_depth": [4, 6, 8],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__n_estimators": [200, 400],
    }

    grid_search = GridSearchCV(
        build_preprocessing_pipeline(
            XGBClassifier(
                scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr",
                n_jobs=-1,
                random_state=42,
                tree_method="hist",
            )
        ),
        param_grid,
        scoring="average_precision",   
        cv=cv,
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(X_train, y_train)
    print("Best params:", grid_search.best_params_)
    print("Best PR-AUC:", grid_search.best_score_)
    return grid_search.best_estimator_


def find_best_threshold(pipe, X_val, y_val):
    y_score = pipe.predict_proba(X_val)[:, 1]
    p, r, t = precision_recall_curve(y_val, y_score)
    f1 = 2 * p * r / (p + r + 1e-10)
    best_idx = np.argmax(f1[:-1])
    return float(t[best_idx]), float(f1[best_idx])


# all mlflow logic is separated into a decorator
@mlflow_run
def train_model():
    df = load_data()
    X = df.drop(columns=["Class", "Time"])
    y = df["Class"]


    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    save_test_data(X_test)


    # train*val/test split
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
    )

    best_pipe = tune(X_train, y_train)

    threshold, val_f1 = find_best_threshold(best_pipe, X_val, y_val)
    print(f"Optimal threshold: {threshold:.4f} (val F1={val_f1:.4f})")

    y_score = best_pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_score >= threshold).astype(int)

    evaluate(y_pred, y_test, y_score)

    params = {
        "model": "xgboost",
        "threshold": threshold,
        **best_pipe.named_steps["classifier"].get_params(),
    }
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_score),
        "pr_auc": average_precision_score(y_test, y_score),
    }

    return {
        "X_train": X_train,
        "y_train": y_train,
        "params": params,
        "metrics": metrics,
        "model": best_pipe,
        "threshold": threshold,
    }



def main():
    # ml flow setup - obviously)
    setup_mlflow()
    train_model()
    
 
if __name__ == "__main__":
    main()
