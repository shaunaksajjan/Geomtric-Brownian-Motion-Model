# 📈 GBM Stock Price Forecaster

Forecasts a range of future stock prices using Geometric Brownian Motion (GBM) and Monte Carlo simulation, then tests those forecasts against past data.

**Live app:** [Open the forecaster](https://shaunak-geometric-brownian-motion-model-forecaster.streamlit.app/)

## Features
- Daily, weekly and monthly price history (candlestick or line)
- Return statistics: volatility, skewness, excess kurtosis, Jarque–Bera test
- Monte Carlo forecast with 100 to 5,000 simulated paths
- Forecast cone and price distribution charts
- Holdout and rolling walk-forward backtests

## Model
$$S_{t+k} = S_t \exp\left(k\left(\mu - \tfrac{\sigma^2}{2}\right) + \sigma \sum_{i=1}^{k} Z_i\right), \quad Z_i \sim N(0,1)$$

## Limitations
GBM assumes independent, normally distributed log returns with constant drift and volatility. It ignores jumps and volatility clustering. This is an educational project, not investment advice.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Built with
Python, Streamlit, yfinance, NumPy, pandas, SciPy, Plotly
