"""Learning-curve calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import learning_curve, StratifiedKFold

from src.methodology.workflow import classification_pipeline


def classification_learning_curve(
    features: pd.DataFrame,
    target: pd.Series,
) -> pd.DataFrame:
    pipeline = classification_pipeline(features)
    splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )
    sizes, train_scores, validation_scores = learning_curve(
        pipeline,
        features,
        target,
        cv=splitter,
        scoring="balanced_accuracy",
        train_sizes=np.linspace(0.15, 1.0, 7),
        shuffle=True,
        random_state=42,
        n_jobs=1,
    )

    return pd.DataFrame({
        "training_samples": sizes,
        "train_mean": np.mean(train_scores, axis=1),
        "train_std": np.std(train_scores, axis=1),
        "validation_mean": np.mean(validation_scores, axis=1),
        "validation_std": np.std(validation_scores, axis=1),
    })
