"""Real-data endpoints for the AirSense AI dashboard."""
from pathlib import Path

import pandas as pd
import yaml
from fastapi import APIRouter

from app.main import model, FEATURES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
router = APIRouter(prefix="/dashboard-data", tags=["Dashboard"])


def load_actual():
    train = pd.read_csv(DATA / "train.csv")
    later = pd.read_csv(DATA / "later.csv")
    df = pd.concat([train, later], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    industrial = df["station_zone"].eq("Industrial")
    df.loc[industrial & (df["pm25_today"] > 1000), "pm25_today"] /= 1000
    df.loc[industrial & (df["pm25_next_day"] > 1000), "pm25_next_day"] /= 1000
    df.loc[df["temp_c"] == 999, "temp_c"] = float("nan")
    return df.sort_values("date")


def load_findings():
    with open(ROOT / "reports" / "findings.yaml") as f:
        return yaml.safe_load(f)


def predict_row(row):
    X = pd.DataFrame(
        [{col: row[col] for col in FEATURES}],
        columns=FEATURES,
    )
    return float(model.predict(X)[0])


@router.get("/home")
def home_data():
    df = load_actual()
    latest = df.iloc[-1]
    history = df.groupby("date", as_index=False)["pm25_next_day"].mean().tail(7)

    # Historical targets refer to the following calendar day.
    trend = [
        {
            "date": r["date"].strftime("%Y-%m-%d"),
            "actual": round(float(r["pm25_next_day"]), 2),
        }
        for _, r in history.iterrows()
    ]

    forecast = predict_row(latest)
    return {
        "source": "train.csv + later.csv",
        "latest_observation_date": latest["date"].strftime("%Y-%m-%d"),
        "forecast_target_date": (
            latest["date"] + pd.Timedelta(days=1)
        ).strftime("%Y-%m-%d"),
        "latest_pm25_today": round(float(latest["pm25_today"]), 2),
        "predicted_next_day_pm25": round(forecast, 2),
        "trend_7_days": trend,
        "forecast_type": "Model prediction from latest labelled observation",
        "model": "mp252-pm25-regressor",
    }


@router.get("/city-insights")
def city_insights():
    df = load_actual()
    findings = load_findings()

    zone_stats = (
        df.groupby("station_zone")["pm25_today"]
        .agg(["mean", "min", "max", "count"])
        .round(2)
        .reset_index()
        .to_dict(orient="records")
    )

    correlations = {}
    for col in [
        "traffic_index", "wind_kmph", "humidity_pct",
        "temp_c", "stubble_fires"
    ]:
        correlations[col] = round(
            float(df[col].corr(df["pm25_today"])), 4
        )

    recent = df.tail(7)
    previous = df.iloc[-14:-7]

    return {
        "source": "train.csv + later.csv",
        "date_range": {
            "start": df["date"].min().strftime("%Y-%m-%d"),
            "end": df["date"].max().strftime("%Y-%m-%d"),
        },
        "zone_statistics": zone_stats,
        "feature_correlations_with_pm25_today": correlations,
        "last_7_days_mean": round(float(recent["pm25_today"].mean()), 2),
        "previous_7_days_mean": round(float(previous["pm25_today"].mean()), 2),
        "most_drifted_feature": findings["monitoring"]["most_drifted_feature"],
        "psi": findings["monitoring"]["psi"],
        "note": "Historical dataset analysis; correlations do not imply causation.",
    }


@router.get("/action-guide")
def action_guide():
    findings = load_findings()
    monitoring = findings["monitoring"]

    v1 = monitoring["mae_v1_on_check"]
    v2 = monitoring["mae_v2_on_check"]
    improvement = ((v1 - v2) / v1) * 100

    return {
        "champion_model": findings["tracking"]["registered_model_name"],
        "champion_version": findings["tracking"]["champion_version"],
        "v1_mae": round(v1, 2),
        "v2_mae": round(v2, 2),
        "improvement_percent": round(improvement, 2),
        "promotion_decision": monitoring["decision"],
        "zone_mae": monitoring["mae_by_group"],
        "worst_served_zone": monitoring["worst_served_group"],
        "highest_drift_feature": monitoring["most_drifted_feature"],
        "highest_drift_psi": monitoring["psi"][monitoring["most_drifted_feature"]],
    }
