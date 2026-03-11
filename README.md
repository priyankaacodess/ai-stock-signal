# AI Stock Signal Dashboard

Live Streamlit dashboard that predicts **next-day up/down probability** for a stock using:

- Moving averages
- RSI
- MACD
- Volume signals
- Volatility

Model stack:

- `pandas`, `scikit-learn`, `xgboost`, `yfinance`
- `streamlit`, `plotly`

## What it does

1. Downloads daily OHLCV with `yfinance`
2. Builds technical features
3. Trains an `XGBClassifier` on historical data (time-based split)
4. Produces a live probability signal: `P(next day return > 0)`
5. Displays charts + latest signal in a dashboard

## Project structure

- `app.py`: Streamlit app
- `src/data.py`: market data fetch
- `src/features.py`: indicator and feature engineering
- `src/model.py`: model training and inference helpers
- `requirements.txt`: dependencies

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

## Notes

- This is a directional ML signal, not financial advice.
- The app retrains on refresh using the latest fetched data.
- Default threshold logic:
  - `P(up) >= bullish threshold` -> `BULLISH`
  - `P(up) <= bearish threshold` -> `BEARISH`
  - otherwise -> `NEUTRAL`

## Troubleshooting

- Always run inside project `.venv` to avoid Anaconda dependency conflicts.
- If `xgboost` fails with `libomp` errors on macOS, the app automatically uses a sklearn fallback model.
- To enable true XGBoost on macOS, install OpenMP and reinstall xgboost:

```bash
brew install libomp
source .venv/bin/activate
pip install --force-reinstall xgboost
```
