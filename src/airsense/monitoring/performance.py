"""Regression performance metrics, including station-zone breakdown."""
import pandas as pd
from sklearn.metrics import mean_absolute_error


def regression_mae(actual, predicted):
    return float(mean_absolute_error(actual, predicted))


def mae_by_group(actual, predicted, groups):
    frame = pd.DataFrame({
        "actual": actual,
        "predicted": predicted,
        "group": groups,
    })
    return {
        str(group): float(mean_absolute_error(part["actual"], part["predicted"]))
        for group, part in frame.groupby("group")
    }
