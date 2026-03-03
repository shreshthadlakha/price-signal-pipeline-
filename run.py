"""
MLOps-style batch job: OHLCV signal pipeline.
Usage: python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_job")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    # File handler
    fh = logging.FileHandler(log_file)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


def write_metrics(output_path: str, data: dict):
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    required = ["seed", "window", "version"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"Missing required config fields: {missing}")

    if not isinstance(cfg["seed"], int):
        raise ValueError("Config field 'seed' must be an integer")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError("Config field 'window' must be a positive integer")

    return cfg


def load_dataset(input_path: str) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if path.stat().st_size == 0:
        raise ValueError("Input file is empty")

    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        raise ValueError(f"Invalid CSV format: {e}")

    if df.empty:
        raise ValueError("Dataset has no rows")

    if "close" not in df.columns:
        raise ValueError(f"Missing required column 'close'. Found: {list(df.columns)}")

    return df


def run_pipeline(args):
    log_file = args.log_file
    output_path = args.output
    version = "v1"  # fallback before config loads

    logger = setup_logging(log_file)
    logger.info("=== Job started ===")

    start_time = time.time()

    try:
        # 1. Load + validate config
        logger.info(f"Loading config from: {args.config}")
        cfg = load_config(args.config)
        seed = cfg["seed"]
        window = cfg["window"]
        version = cfg["version"]
        logger.info(f"Config loaded — seed={seed}, window={window}, version={version}")

        np.random.seed(seed)

        # 2. Load + validate dataset
        logger.info(f"Loading dataset from: {args.input}")
        df = load_dataset(args.input)
        logger.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")

        # 3. Rolling mean on 'close'
        logger.info(f"Computing rolling mean with window={window}")
        df["rolling_mean"] = df["close"].rolling(window=window).mean()
        # First (window-1) rows will have NaN rolling_mean; exclude from signal
        valid_mask = df["rolling_mean"].notna()
        logger.info(f"Rolling mean computed — {valid_mask.sum()} valid rows (excluded {(~valid_mask).sum()} warmup rows)")

        # 4. Signal generation
        logger.info("Generating binary signal (1 if close > rolling_mean, else 0)")
        df["signal"] = 0
        df.loc[valid_mask, "signal"] = (df.loc[valid_mask, "close"] > df.loc[valid_mask, "rolling_mean"]).astype(int)

        # 5. Metrics
        rows_processed = len(df)
        signal_rate = round(float(df.loc[valid_mask, "signal"].mean()), 4)
        latency_ms = int((time.time() - start_time) * 1000)

        logger.info(f"Metrics — rows_processed={rows_processed}, signal_rate={signal_rate}, latency_ms={latency_ms}ms")

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }

        write_metrics(output_path, metrics)
        logger.info(f"Metrics written to: {output_path}")
        logger.info("=== Job completed successfully ===")

        print(json.dumps(metrics, indent=2))
        return 0

    except Exception as e:
        logger.error(f"Job failed: {e}", exc_info=True)

        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": str(e),
        }
        write_metrics(output_path, error_metrics)
        logger.info(f"Error metrics written to: {output_path}")
        logger.info("=== Job ended with error ===")

        print(json.dumps(error_metrics, indent=2))
        return 1


def main():
    parser = argparse.ArgumentParser(description="MLOps batch job: OHLCV signal pipeline")
    parser.add_argument("--input",    required=False, help="Path to input CSV file")
    parser.add_argument("--config",   required=False, help="Path to YAML config file")
    parser.add_argument("--output",   required=False, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=False, help="Path to log file")
    args = parser.parse_args()

    # Soft defaults: use files relative to this script if args are not provided.
    base_dir = Path(__file__).resolve().parent
    args.input = args.input or str(base_dir / "data.csv")
    args.config = args.config or str(base_dir / "config.yaml")
    args.output = args.output or str(base_dir / "metrics.json")
    args.log_file = args.log_file or str(base_dir / "run.log")

    sys.exit(run_pipeline(args))


if __name__ == "__main__":
    main()
