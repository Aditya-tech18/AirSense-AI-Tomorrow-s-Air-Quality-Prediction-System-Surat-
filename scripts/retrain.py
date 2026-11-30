"""Train V2 on the earlier later-data window and promote only after 10% gain."""
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient

from airsense.config import load_data_config, read_yaml_mapping
from airsense.data.preprocessing import prepare_split
from airsense.monitoring.retraining import train_and_compare_v2, should_promote


def main():
    root = Path(__file__).resolve().parents[1]
    paths, rules = load_data_config(root / "params.yaml")
    params = read_yaml_mapping(root / "params.yaml")
    settings = read_yaml_mapping(root / params["model"]["settings"])
    findings = read_yaml_mapping(paths["findings"])

    train_raw = pd.read_csv(paths["train"], dtype={"record_id": "string"})
    later_raw = pd.read_csv(paths["later"], dtype={"record_id": "string"})
    train_x, train_y, _ = prepare_split(
        train_raw, rules, split="train", findings=findings["data_issues"]
    )
    later_x, later_y, later_meta = prepare_split(later_raw, rules, split="later")
    v1 = joblib.load(root / settings["artifact_path"])

    v2, v1_mae, v2_mae, check_mask = train_and_compare_v2(
        v1, later_x, later_y, later_meta["date"], train_x, train_y
    )
    promote = should_promote(v1_mae, v2_mae, 0.10)

    monitoring = findings.setdefault("monitoring", {})
    monitoring["mae_v1_on_check"] = v1_mae
    monitoring["mae_v2_on_check"] = v2_mae
    monitoring["decision"] = "promote_v2" if promote else "retain_v1"

    if promote:
        mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
        experiment_name = f"{settings['experiment_name']}-local"
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name="v2-retraining") as run:
            mlflow.log_params({
                "training_rows_original": len(train_x),
                "training_rows_later": int((~check_mask).sum()),
                "check_rows": int(check_mask.sum()),
                "promotion_threshold": 0.10,
            })
            mlflow.log_metrics({"v1_check_mae": v1_mae, "v2_check_mae": v2_mae})
            info = mlflow.sklearn.log_model(
                v2, name="model",
                registered_model_name=settings["registered_model_name"],
                skops_trusted_types=[
                    "numpy.dtype",
                    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
                ],
            )
        version = str(info.registered_model_version)
        MlflowClient().set_registered_model_alias(
            settings["registered_model_name"], "champion", version
        )
        joblib.dump(v2, root / settings["artifact_path"], compress=3)
        findings["tracking"]["champion_version"] = int(version)
        findings["tracking"]["best_run_id"] = run.info.run_id

    temp = paths["findings"].with_suffix(".yaml.tmp")
    temp.write_text(yaml.safe_dump(findings, sort_keys=False), encoding="utf-8")
    temp.replace(paths["findings"])

    print(f"V1 check MAE: {v1_mae:.4f}")
    print(f"V2 check MAE: {v2_mae:.4f}")
    print(f"Promotion decision: {monitoring['decision']}")
    if promote:
        print(f"V2 promoted: registry version {version}")
    else:
        print("V1 retained: V2 did not meet the 10% improvement requirement.")


if __name__ == "__main__":
    main()
