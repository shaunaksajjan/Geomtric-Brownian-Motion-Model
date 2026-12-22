"""GBM stock forecaster with walk-forward backtesting. Run: streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy import stats

PPY = {"1d": 252, "1wk": 52, "1mo": 12}          # candles per year
PERIOD = {"1d": "D", "1wk": "W-FRI", "1mo": "M"}  # pandas period codes
MIN_CANDLES, TEMPLATE, Z90 = 30, "plotly_white", stats.norm.ppf(0.95)


# ---------- Data ----------
@st.cache_data(ttl=3600, show_spinner="Fetching price history...")
def fetch_data(ticker: str):
    """Full daily history (split/dividend adjusted) plus name and currency."""
    tk = yf.Ticker(ticker)
    df = tk.history(period="max", interval="1d", auto_adjust=True)
    if df.empty:  # raising means failures are never cached
        raise ValueError("No data. The symbol may be invalid or delisted.")
    df.index = df.index.tz_localize(None).normalize()
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df = df[(df > 0).all(axis=1)]
    try:
        info = tk.info
    except Exception:  # metadata is optional
        info = {}
    name = info.get("longName") or info.get("shortName") or ticker
    return df, name, info.get("currency") or "N/A"


def to_candles(daily: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Aggregate daily bars; each candle is dated by its last trading day."""
    d = daily.assign(Date=daily.index)
    out = d.groupby(d.index.to_period(PERIOD[tf])).agg(
        Date=("Date", "last"), Open=("Open", "first"), High=("High", "max"),
        Low=("Low", "min"), Close=("Close", "last"))
    return out


def complete_only(candles, full_daily, end, tf):
    """Drop a final candle that is still forming or cut off by the end date."""
    if candles.empty:
        return candles.set_index("Date")
    last = candles.index[-1]
    forming = last.end_time.normalize() >= pd.Timestamp.today().normalize()
    later = full_daily.index[full_daily.index > end]
    cut = len(later) > 0 and later[0].to_period(PERIOD[tf]) == last
    return (candles.iloc[:-1] if forming or cut else candles).set_index("Date")


# ---------- Model ----------
def calibrate(close: pd.Series):
    r = np.log(close / close.shift()).dropna()
    rbar, s = r.mean(), r.std(ddof=1)
    return r, rbar, s, rbar + 0.5 * s**2


def simulate(s0, mu, sigma, n, paths, seed):
    """Vectorised exact GBM solution, dt = 1 candle. Shape: (n + 1, paths)."""
    z = np.random.default_rng(seed).standard_normal((n, paths))
    log_path = np.cumsum((mu - 0.5 * sigma**2) + sigma * z, axis=0)
    return s0 * np.exp(np.vstack([np.zeros(paths), log_path]))


def future_dates(last, n, tf):
    if tf == "1d":  # weekdays only; exchange holidays are not modelled
        return pd.bdate_range(last + pd.offsets.BDay(1), periods=n)
    unit = "weeks" if tf == "1wk" else "months"
    return pd.DatetimeIndex([last + pd.DateOffset(**{unit: k}) for k in range(1, n + 1)])


def rolling_backtest(close, n, mu_custom):
    """Expanding-window, non-overlapping tests of the N-step 90% interval."""
    rows, origin = [], len(close) - n
    while origin >= MIN_CANDLES:
        _, rbar, s, mu = calibrate(close.iloc[:origin])
        mu = mu if mu_custom is None else mu_custom
        start, actual = close.iloc[origin - 1], close.iloc[origin + n - 1]
        z = (np.log(actual / start) - n * (mu - 0.5 * s**2)) / (s * np.sqrt(n))
        rows.append((close.index[origin - 1], actual, abs(z) <= Z90, stats.norm.cdf(z)))
        origin -= n
    return pd.DataFrame(rows[::-1], columns=["Origin", "Actual", "Inside", "Percentile"])


# ---------- Charts ----------
BLUE, INK, RED = "#4f46e5", "#1f2937", "#dc2626"
UNIT = {"1d": "day", "1wk": "week", "1mo": "month"}
TF_NAME = {"1d": "Daily", "1wk": "Weekly", "1mo": "Monthly"}
CSS = """<style>
[data-testid="stMetric"]{background:#fff;border-radius:14px}
[data-testid="stMetricValue"]{font-size:1.5rem}
</style>"""


def style(fig, title, ytitle, xtitle="Date"):
    fig.update_layout(template=TEMPLATE, title=title, height=480, hovermode="x unified",
                      xaxis_title=xtitle, yaxis_title=ytitle, paper_bgcolor="white",
                      xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=-0.2))
    return fig


def show(fig, note):
    with st.container(border=True):
        st.plotly_chart(fig, theme=None)
        st.caption(note)


def cards(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value, border=True)


def cone_chart(history, dates, sims, ccy, title, actual=None):
    x = pd.DatetimeIndex([history.index[-1]]).append(dates)
    q = np.percentile(sims, [5, 25, 50, 75, 95], axis=1)
    fig = go.Figure()
    for i in range(min(15, sims.shape[1])):
        fig.add_scatter(x=x, y=sims[:, i], mode="lines", line=dict(width=0.7, color="gray"),
                        opacity=0.3, name="Example simulated paths", legendgroup="p",
                        showlegend=i == 0, hoverinfo="skip")
    for lo, hi, label, alpha in [(0, 4, "90% of simulations", 0.13),
                                 (1, 3, "Middle 50% of simulations", 0.28)]:
        fig.add_scatter(x=x, y=q[hi], line_width=0, showlegend=False, name=f"Top of {label}")
        fig.add_scatter(x=x, y=q[lo], line_width=0, fill="tonexty", name=label,
                        fillcolor=f"rgba(79,70,229,{alpha})")
    fig.add_scatter(x=x, y=q[2], name="Median price", line=dict(color=BLUE, dash="dash"))
    fig.add_scatter(x=history.index, y=history, name="Past closing price", line_color=INK)
    if actual is not None:
        fig.add_scatter(x=actual.index, y=actual, name="What actually happened",
                        mode="lines+markers", line_color=RED)
    return style(fig, title, f"Price ({ccy})")


def dist_chart(values, pdf, title, xlabel, marks=()):
    fig = go.Figure(go.Histogram(x=values, histnorm="probability density", nbinsx=80,
                                 name="Observed or simulated", marker_color="#a5b4fc"))
    x = np.linspace(np.min(values), np.max(values), 400)
    fig.add_scatter(x=x, y=pdf(x), name="What the model assumes", line_color=INK)
    for label, v in marks:
        fig.add_vline(x=v, line_dash="dash", annotation_text=label)
    return style(fig, title, "Probability density", xlabel)


# ---------- App ----------
def main():
    st.set_page_config(page_title="Stock price forecaster", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Stock price forecaster")
    st.caption("A Geometric Brownian Motion (GBM) model, tested against past data. "
               "Not investment advice.")
    sb = st.sidebar
    sb.header("Choose a stock")
    ticker = sb.text_input("Stock symbol (ticker)", "RELIANCE.NS",
                           help="NSE: TCS.NS. BSE: 500325.BO. US: NVDA, AAPL.").strip().upper()
    if not ticker:
        st.info("Enter a stock symbol to begin.")
        return
    try:
        daily, name, ccy = fetch_data(ticker)
    except Exception as e:
        st.error(f"Could not load {ticker}: {e} Check the symbol or retry later.")
        return
    if daily.empty:
        st.error(f"{ticker} has no usable price rows.")
        return
    first, latest = daily.index[0].date(), daily.index[-1].date()

    sb.header("Past data to use")
    start = sb.date_input("From", first, first, latest, key=f"start_{ticker}")
    end = sb.date_input("To", latest, first, latest, key=f"end_{ticker}")
    tf = sb.selectbox("Price interval", list(PPY), format_func=TF_NAME.get)
    kind = sb.radio("Price chart style", ["Candlestick", "Line"], horizontal=True)
    unit, ppy = UNIT[tf], PPY[tf]

    sb.header("Forecast settings")
    n = int(sb.number_input(f"How many {unit}s ahead", 1, 1000, 20))
    paths = sb.slider("Number of simulations", 100, 5000, 1000, 100)
    fixed = sb.checkbox("Same random results on each run", True)
    seed = int(sb.number_input("Random seed", 0, value=42)) if fixed else None
    drift = sb.radio("Expected return used in forecast",
                     ["Based on past data", "Set my own (default 0%)"])
    mu_custom = None
    if drift != "Based on past data":
        mu_custom = sb.number_input("Annual expected return, continuously compounded (%)",
                                    -100.0, 200.0, 0.0) / 100 / ppy

    if start >= end:
        st.error("The From date must be before the To date.")
        return
    window = daily.loc[str(start):str(end)]
    if window.empty:
        st.error("No trading data in this date range.")
        return
    candles = to_candles(window, tf)
    model = complete_only(candles, daily, pd.Timestamp(end), tf)
    ready = len(model) >= MIN_CANDLES
    if ready:
        close = model.Close
        r, rbar, s, mu_hat = calibrate(close)
        ready = np.isfinite(s) and s > 0

    st.subheader(f"{name} ({ticker})")
    st.caption(f"Data available from {first} to {latest}. Prices in {ccy}, "
               "adjusted for splits and dividends.")
    if ready:
        mu = mu_hat if mu_custom is None else mu_custom
        sims = simulate(close.iloc[-1], mu, s, n, paths, seed)
        end_px = sims[-1]
        p5, p50, p95 = np.percentile(end_px, [5, 50, 95])
        cards([("Last close used", f"{close.iloc[-1]:,.2f}"),
               ("Median price", f"{p50:,.2f}"),
               ("Average simulated price", f"{end_px.mean():,.2f}"),
               ("90% simulated price range", f"{p5:,.0f} to {p95:,.0f}")])

    t_hist, t_stats, t_fc, t_bt = st.tabs(
        ["Price history", "Return statistics", "Forecast", "Accuracy test"])
    with t_hist:
        c = candles.set_index("Date")
        if kind == "Candlestick":
            fig = go.Figure(go.Candlestick(x=c.index, open=c.Open, high=c.High,
                                           low=c.Low, close=c.Close, name=ticker))
        else:
            fig = go.Figure(go.Scatter(x=c.index, y=c.Close, name="Closing price",
                                       line_color=BLUE))
        show(style(fig, f"{TF_NAME[tf]} price history", f"Price ({ccy})"),
             "Drag across the chart to zoom. Double-click to reset.")

    if not ready:
        for tab in (t_stats, t_fc, t_bt):
            tab.warning(f"At least {MIN_CANDLES} complete {unit}s of changing prices are "
                        "needed. Widen the dates or choose a shorter interval.")
        return

    with t_stats:
        cards([("Annualised log return (continuously compounded)", f"{rbar * ppy:.2%}"),
               ("Effective annual rate", f"{np.expm1(rbar * ppy):.2%}")])
        st.dataframe(pd.DataFrame({
            "Measure": ["Average log return",
                        "Volatility (standard deviation of log returns)",
                        "Expected return rate, μ (continuously compounded)"],
            f"Per {unit}": [f"{v:.4%}" for v in (rbar, s, mu_hat)],
            "Per year": [f"{v:.2%}" for v in (rbar * ppy, s * np.sqrt(ppy), mu_hat * ppy)],
        }), hide_index=True)
        skew, kurt, p = stats.skew(r), stats.kurtosis(r), stats.jarque_bera(r).pvalue
        cards([("Skewness (lopsidedness; normal = 0)", f"{skew:.3f}"),
               ("Excess kurtosis (fat tails; normal = 0)", f"{kurt:.3f}"),
               ("Normality test p-value (Jarque–Bera)", f"{p:.3g}")])
        issues = []
        if kurt > 1:
            issues.append("extreme moves are more common than the model assumes")
        if abs(skew) > 0.5:
            issues.append(f"returns have {'negative' if skew < 0 else 'positive'} skew")
        if p < 0.05:
            st.warning("Returns do not look normally distributed. "
                       + ("; ".join(issues).capitalize() + ". " if issues else "")
                       + "Treat extreme-price probabilities with caution.")
        else:
            st.info("The test does not reject normality. That is not proof returns are normal.")
        show(dist_chart(r, stats.norm(rbar, s).pdf, f"Spread of {TF_NAME[tf].lower()} returns",
                        f"Log return per {unit}"),
             "Bars are past returns. The line is the bell curve the model assumes.")
        with st.expander("Model math and assumptions"):
            st.latex(r"r_t=\ln(P_t/P_{t-1}),\quad \hat\mu=\bar r+\tfrac12 s^2,\quad "
                     r"\text{Effective annual rate}=e^{\bar r\times m}-1")
            st.markdown(f"m = {ppy} {unit}s per year. Returns scale by m, volatility by √m.")

    with t_fc:
        show(cone_chart(close.iloc[-max(120, 3 * n):], future_dates(close.index[-1], n, tf),
                        sims, ccy, f"Forecast for the next {n} {unit}s"),
             "Darker shading holds the middle half of simulations. Future dates are approximate.")
        model_dist = stats.lognorm(s * np.sqrt(n),
                                   scale=close.iloc[-1] * np.exp((mu - 0.5 * s**2) * n))
        show(dist_chart(end_px, model_dist.pdf, f"Simulated prices after {n} {unit}s",
                        f"Price ({ccy})", [("5th", p5), ("Median price", p50), ("95th", p95)]),
             "A taller area means prices there came up more often in the simulations.")
        with st.expander("Model math and assumptions"):
            st.latex(r"S_{t+k}=S_t\exp\left(k(\hat\mu-\tfrac12\hat\sigma^2)+"
                     r"\hat\sigma\sum_{i=1}^kZ_i\right),\quad Z_i\sim\mathcal N(0,1)")
            st.markdown("Assumes independent normal log returns with constant expected return "
                        "and volatility. No jumps or volatility clustering, and uncertainty "
                        "in the estimates is ignored.")

    with t_bt:
        if len(close) - n < MIN_CANDLES:
            st.warning("Not enough past data for this test. Forecast fewer periods "
                       "or widen the dates.")
            return
        train, test = close.iloc[:-n], close.iloc[-n:]
        _, _, s_tr, mu_tr = calibrate(train)
        if s_tr <= 0:
            st.error("Training prices never change.")
            return
        bt = simulate(train.iloc[-1], mu_tr if mu_custom is None else mu_custom,
                      s_tr, n, paths, seed)
        lo, hi = np.percentile(bt, [5, 95], axis=1)
        inside = (test.values >= lo[1:]) & (test.values <= hi[1:])
        cards([("Actual prices inside the 90% range", f"{inside.mean():.0%}"),
               ("Final price inside the range", "Yes" if inside[-1] else "No")])
        show(cone_chart(train.iloc[-max(120, 3 * n):], test.index, bt, ccy,
                        f"Test on the last {n} {unit}s", actual=test),
             f"The model only saw data up to {train.index[-1].date()}.")
        roll = rolling_backtest(close, n, mu_custom)
        hits, total = int(roll.Inside.sum()), len(roll)
        ci = stats.binomtest(hits, total).proportion_ci(method="wilson")
        st.subheader("Repeated test over many past periods")
        cards([("Periods tested", total),
               ("Final price inside range (target 90%)", f"{hits / total:.0%}"),
               ("95% confidence interval for that", f"{ci.low:.0%} to {ci.high:.0%}")])
        fig = go.Figure(go.Scatter(x=roll.Origin, y=roll.Percentile * 100, mode="markers",
                                   name="Actual result", marker_color=BLUE))
        for level in (5, 95):
            fig.add_hline(y=level, line_dash="dash", line_color=RED)
        show(style(fig, "Where each actual price landed", "Percentile of forecast",
                   "Forecast start date"),
             "Dots between the red lines were inside the 90% range.")
        with st.expander("Model math and assumptions"):
            st.markdown("Each test uses only earlier data, and test periods do not overlap. "
                        "One period alone says little, and tuning settings to improve the "
                        "score is overfitting.")


if __name__ == "__main__":
    main()
