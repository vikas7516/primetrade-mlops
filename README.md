# MLOps Signal Pipeline

A batch processing pipeline that ingests OHLCV market data, computes a rolling mean on the close price, generates a binary trading signal, and outputs structured metrics with full logging.

---

## Local Run

**Install dependencies**
```bash
pip install -r requirements.txt
```

**Run the pipeline**
```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

---

## Docker Build & Run

**Build the image**
```bash
docker build -t mlops-task .
```

**Run the container**
```bash
docker run --rm mlops-task
```

The container runs the pipeline at build time and prints `metrics.json` to stdout on `docker run`.

---

## Config (config.yaml)

| Field | Description |
|-------|-------------|
| `seed` | Random seed for reproducibility |
| `window` | Rolling mean window size |
| `version` | Pipeline version tag written to metrics output |

---

## Example metrics.json

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.499,
  "latency_ms": 134,
  "seed": 42,
  "status": "success"
}
```

> Note: `rows_processed` is 9996 rather than 10000 because the first 4 rows (window-1) lack a valid rolling mean and are excluded from signal computation.

---

## Signal Logic

- `rolling_mean` = rolling mean of `close` over the configured window
- `signal = 1` if `close > rolling_mean`, else `signal = 0`
- Rows without a valid rolling mean (warm-up period) are excluded from metrics