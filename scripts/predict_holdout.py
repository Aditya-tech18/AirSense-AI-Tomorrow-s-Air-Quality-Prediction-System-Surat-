"""Generate the required record_id,prediction submission file."""
from pathlib import Path
import joblib
import pandas as pd
from airsense.config import load_data_config
from airsense.data.preprocessing import prepare_split


def main():
    root = Path(__file__).resolve().parents[1]
    paths, rules = load_data_config(root / "params.yaml")
    raw = pd.read_csv(paths["holdout"], dtype={"record_id": "string"})
    features, _, metadata = prepare_split(raw, rules, split="holdout")
    model = joblib.load(root / "models/model.joblib")
    output = pd.DataFrame({
        "record_id": metadata["record_id"].astype(str),
        "prediction": model.predict(features),
    })
    destination = root / "predictions" / "holdout_predictions.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    print(f"Saved {len(output)} predictions to {destination}")
    print("Columns:", list(output.columns))


if __name__ == "__main__":
    main()
