import os, yaml
from dotenv import load_dotenv
load_dotenv()


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
        cfg.setdefault("mlflow", {})
        cfg["mlflow"]["tracking_uri"] = os.getenv("MLFLOW_TRACKING_URI", cfg["mlflow"].get("tracking_uri", "mlruns"))
    return cfg