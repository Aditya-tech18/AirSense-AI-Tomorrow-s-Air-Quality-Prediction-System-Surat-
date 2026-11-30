"""Calculate feature drift and V1 performance on the later labelled dataset."""
from pathlib import Path
import joblib
import pandas as pd
import yaml

from airsense.config import load_data_config, read_yaml_mapping
from airsense.data.preprocessing import prepare_split
from airsense.monitoring.drift import calculate_feature_psi
from airsense.monitoring.performance import regression_mae, mae_by_group


def main():
    root = Path(__file__).resolve().parents[1]
    paths, rules = load_data_config(root / "params.yaml")
    findings = read_yaml_mapping(paths["findings"])
    train_raw = pd.read_csv(paths["train"], dtype={"record_id": "string"})
    later_raw = pd.read_csv(paths["later"], dtype={"record_id": "string"})

    train_x, _, _ = prepare_split(
        train_raw, rules, split="train", findings=findings["data_issues"]
    )
    later_x, later_y, later_meta = prepare_split(later_raw, rules, split="later")
    model = joblib.load(root / "models/model.joblib")

    numeric = [f for f in rules["features"] if f not in rules["categories"]]
    psi = calculate_feature_psi(train_x, later_x, numeric, bins=10)
    predictions = model.predict(later_x)
    zone_mae = mae_by_group(later_y, predictions, later_meta["station_zone"])

    monitoring = findings.setdefault("monitoring", {})
    monitoring["psi"] = psi
    monitoring["most_drifted_feature"] = max(psi, key=psi.get)
    monitoring["mae_by_group"] = zone_mae
    monitoring["worst_served_group"] = max(zone_mae, key=zone_mae.get)
    monitoring["mae_v1_on_check"] = regression_mae(later_y, predictions)

    temp = paths["findings"].with_suffix(".yaml.tmp")
    temp.write_text(yaml.safe_dump(findings, sort_keys=False), encoding="utf-8")
    temp.replace(paths["findings"])

    print("V1 MAE on later dataset:", round(monitoring["mae_v1_on_check"], 4))
    print("PSI by numerical feature:")
    for name, value in psi.items():
        print(f"  {name}: {value:.4f}")
    print("MAE by station zone:")
    for name, value in zone_mae.items():
        print(f"  {name}: {value:.4f}")


if __name__ == "__main__":
    main()
