"""Chronological V2 evaluation and conservative promotion decision."""
from sklearn.base import clone
from airsense.models.evaluate import chronological_masks
from airsense.monitoring.performance import regression_mae


def train_and_compare_v2(v1, later_features, later_labels, later_dates,
                         original_features, original_labels):
    training_mask, check_mask = chronological_masks(later_dates, 0.30)

    v2 = clone(v1)
    import pandas as pd
    combined_features = pd.concat(
        [original_features, later_features.loc[training_mask]], ignore_index=True
    )
    combined_labels = pd.concat(
        [original_labels, later_labels.loc[training_mask]], ignore_index=True
    )
    v2.fit(combined_features, combined_labels)

    check_x = later_features.loc[check_mask]
    check_y = later_labels.loc[check_mask]
    v1_mae = regression_mae(check_y, v1.predict(check_x))
    v2_mae = regression_mae(check_y, v2.predict(check_x))
    return v2, v1_mae, v2_mae, check_mask


def should_promote(v1_mae, v2_mae, minimum_improvement=0.10):
    if v1_mae <= 0:
        return False
    return v2_mae <= v1_mae * (1 - minimum_improvement)
