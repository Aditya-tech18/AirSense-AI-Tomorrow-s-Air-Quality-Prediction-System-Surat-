"""Evaluate the current champion on the labelled later dataset."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error
from airsense.config import load_data_config, read_yaml_mapping
from airsense.data.preprocessing import prepare_split


def main():
    root = Path(__file__).resolve().parents[1]
    paths, rules = load_data_config(root / "params.yaml")
    findings = read_yaml_mapping(paths["findings"])
    raw = pd.read_csv(paths["later"], dtype={"record_id": "string"})
    x, y, metadata = prepare_split(raw, rules, split="later")
    model = joblib.load(root / "models/model.joblib")
    predictions = model.predict(x)
    print(f"Later dataset MAE: {mean_absolute_error(y, predictions):.4f}")
    for zone in sorted(metadata["station_zone"].unique()):
        mask = metadata["station_zone"].eq(zone)
        print(f"{zone} MAE: {mean_absolute_error(y[mask], predictions[mask]):.4f}")


if __name__ == "__main__":
    main()
