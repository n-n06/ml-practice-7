import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from imblearn.pipeline import Pipeline as ImbPipeline


def remove_fraud_outliers(X: pd.DataFrame, y: pd.Series,
                           features=("V14", "V12", "V10"),
                           k: float = 1.5) -> tuple[pd.DataFrame, pd.Series]:
    """Drop rows where fraud-class values exceed k * IQR beyond Q1/Q3."""
    mask = pd.Series(True, index=X.index)
    for feat in features:
        fraud_vals = X.loc[y == 1, feat]
        q25, q75 = np.percentile(fraud_vals, [25, 75])
        cut = k * (q75 - q25)
        mask &= X[feat].between(q25 - cut, q75 + cut)
    return X[mask], y[mask]



def build_preprocessing_pipeline(classifier=None, sampler=None) -> Pipeline:
    """
    Returns a composable sklearn / imblearn pipeline.

    Parameters
    ----------
    classifier : estimator, optional
        Any sklearn-compatible classifier. If None, returns a transform-only pipeline.
    sampler : imblearn sampler, optional
        E.g. SMOTE() or NearMiss(). Inserted between scaler and classifier.
        Requires classifier to also be provided.

    Examples
    --------
    # Transform only
    prep = build_preprocessing_pipeline()
    X_transformed = prep.fit_transform(X_train, y_train)

    # Scaler + classifier
    pipe = build_preprocessing_pipeline(LogisticRegression())

    # Scaler + sampler + classifier  (uses imblearn Pipeline automatically)
    pipe = build_preprocessing_pipeline(LogisticRegression(), sampler=SMOTE())
    """
    steps = [("scaler", RobustScaler())]

    if sampler is not None and classifier is not None:
        steps.append(("sampler", sampler))
        steps.append(("classifier", classifier))
        return ImbPipeline(steps)

    if classifier is not None:
        steps.append(("classifier", classifier))

    return Pipeline(steps)


