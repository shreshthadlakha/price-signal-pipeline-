# MLOps Batch Job — OHLCV Signal Pipeline

A minimal MLOps-style batch job that loads OHLCV data, computes a rolling mean on `close`, generates a binary signal, and writes structured metrics + logs.

---

## Project Structure

```
mlops-task/
├── run.py            # Main pipeline script
├── config.yaml       # Job configuration (seed, window, version)
├── data.csv          # Input OHLCV dataset (10,000 rows)
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
├── metrics.json      # Sample output from a successful run
├── run.log           # Sample log from a successful run
└── README.md
```

---

## Local Run

### Prerequisites
- Python 3.9+
- pip

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run
```bash
python run.py \
  --input data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log
```

---

## Docker Build & Run

```bash
docker build -t mlops-task .
docker run --rm mlops-task
```

- Exit code `0` → success  
- Exit code `1` → error (metrics.json still written with error details)

---

## Configuration (`config.yaml`)

| Field   | Type   | Description                        |
|---------|--------|------------------------------------|
| seed    | int    | NumPy random seed for reproducibility |
| window  | int    | Rolling mean window size           |
| version | string | Pipeline version tag               |

---

## Example `metrics.json` (success)

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 25,
  "seed": 42,
  "status": "success"
}
```

## Example `metrics.json` (error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Missing required column 'close'. Found: ['timestamp', 'open']"
}
```

---

## Signal Logic

- Compute `rolling_mean` of `close` with the configured `window`
- First `window - 1` rows have no rolling mean (NaN) and are excluded from signal computation
- `signal = 1` if `close > rolling_mean`, else `signal = 0`
- `signal_rate = mean(signal)` over valid rows only

---

## Reproducibility

Setting `numpy.random.seed(seed)` before any processing ensures deterministic results across runs.
