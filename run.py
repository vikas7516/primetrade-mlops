import argparse
import json
import logging
import time
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    # mirror output to file and stdout
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def load_config(config_path: str, logger: logging.Logger) -> dict:
    # parse config and verify required fields exist
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Config file is empty or not valid YAML")

    required_keys = ["seed", "window", "version"]
    missing = [k for k in required_keys if k not in config]
    if missing:
        raise ValueError(f"Config missing required fields: {missing}")

    logger.info(f"Config loaded — seed={config['seed']}, window={config['window']}, version={config['version']}")
    return config


def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    # validate the csv exists, is non-empty, and has a 'close' column
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path, sep=None, engine="python")
    except Exception as e:
        raise ValueError(f"Could not parse CSV: {e}")

    if df.empty:
        raise ValueError("Input CSV is empty")

    # normalize column names
    df.columns = df.columns.str.strip().str.lower()

    if "close" not in df.columns:
        raise ValueError(f"Required column 'close' not found. Columns present: {list(df.columns)}")

    logger.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")
    return df


def compute_signals(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    logger.info(f"Computing rolling mean with window={window}")

    # rolling mean on the close column; first (window-1) rows will be NaN
    df["rolling_mean"] = df["close"].rolling(window=window).mean()

    # skip warmup rows where rolling mean is still NaN
    df["signal"] = np.nan
    valid_mask = df["rolling_mean"].notna()
    df.loc[valid_mask, "signal"] = (df.loc[valid_mask, "close"] > df.loc[valid_mask, "rolling_mean"]).astype(int)

    valid_rows = valid_mask.sum()
    logger.info(f"Signal generation complete — {valid_rows} rows with valid signals, {len(df) - valid_rows} warm-up rows skipped")

    return df


def compute_metrics(df: pd.DataFrame, config: dict, latency_ms: float, logger: logging.Logger) -> dict:
    valid_signals = df["signal"].dropna()
    rows_processed = len(valid_signals)
    signal_rate = round(float(valid_signals.mean()), 4)

    logger.info(f"Metrics — rows_processed={rows_processed}, signal_rate={signal_rate}, latency_ms={round(latency_ms)}")

    return {
        "version": config["version"],
        "rows_processed": rows_processed,
        "metric": "signal_rate",
        "value": signal_rate,
        "latency_ms": round(latency_ms),
        "seed": config["seed"],
        "status": "success",
    }


def write_metrics(metrics: dict, output_path: str, logger: logging.Logger):
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics written to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="MLOps signal pipeline")
    parser.add_argument("--input",   required=True, help="Path to input CSV")
    parser.add_argument("--config",  required=True, help="Path to YAML config")
    parser.add_argument("--output",  required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path for log file")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    logger.info("=== Job started ===")

    start_time = time.time()

    try:
        config = load_config(args.config, logger)

        # seed early for fully reproducible runs
        np.random.seed(config["seed"])
        logger.info(f"Random seed set to {config['seed']}")

        df = load_dataset(args.input, logger)
        df = compute_signals(df, config["window"], logger)

        latency_ms = (time.time() - start_time) * 1000
        metrics = compute_metrics(df, config, latency_ms, logger)

        write_metrics(metrics, args.output, logger)

        logger.info("=== Job finished — status: success ===")
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)

        # spec requires metrics output on failure
        error_metrics = {
            "version": "v1",
            "status": "error",
            "error_message": str(e),
        }
        try:
            write_metrics(error_metrics, args.output, logger)
        except Exception as write_err:
            logger.error(f"Could not write error metrics: {write_err}")

        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()