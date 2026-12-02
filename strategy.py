import numpy as np
import pandas as pd

START_DATE = "2008-03-01"
END_DATE = "2026-11-01"          # exclusive -> last month = October 2026
TARGET_WEIGHTS = {"VTI": 0.35, "QQQ": 0.20, "VGK": 0.20, "VPL": 0.15, "VWO": 0.10}
BENCHMARKS = ["SPY", "ACWI"]
PORTFOLIO_TICKERS = list(TARGET_WEIGHTS)
ALL_TICKERS = PORTFOLIO_TICKERS + BENCHMARKS
REBALANCING = "annual"           # group's base case (notebook): fixed reference in the app
TRANSACTION_COST = 0.001         # 0.10% of the value traded
PERIODS_PER_YEAR = 12
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=TB3MS"


def load_data():
    import yfinance as yf
    raw = yf.download(ALL_TICKERS, start=START_DATE, end=END_DATE,
                      interval="1mo", auto_adjust=True, progress=False)
    prices = raw["Close"][ALL_TICKERS].copy()
    if prices.index.tz is not None:
        prices.index = prices.index.tz_localize(None)
    prices = prices.groupby(prices.index.to_period("M")).last()
    prices.index = prices.index.to_timestamp()
    expected_months = pd.date_range(START_DATE, END_DATE, freq="MS", inclusive="left")
    prices = prices.reindex(expected_months)
    assert prices.isna().sum().sum() == 0, "Missing prices"
    assert (prices > 0).all().all(), "All prices must be positive"

    log_returns = np.log(prices).diff(1).iloc[1:]

    tb3ms = pd.to_numeric(pd.read_csv(FRED_URL, index_col=0, parse_dates=True).iloc[:, 0], errors="coerce")
    rf = np.log(1 + tb3ms / 100 / 12).reindex(log_returns.index)
    assert rf.isna().sum() == 0, "Risk-free rate missing"
    rf.name = "RF"
    return log_returns, rf


def is_rebalancing_month(date, rule):
    if rule == "monthly":
        return True
    if rule == "quarterly":
        return date.month in (1, 4, 7, 10)
    if rule == "annual":
        return date.month == 1
    if rule == "never":
        return False
    raise ValueError("rule must be 'monthly', 'quarterly', 'annual' or 'never'")


def backtest(log_rets, target_weights, rebalancing="annual", cost=0.001):
    tickers = list(target_weights)
    w_target = pd.Series(target_weights, dtype=float)[tickers]
    simple_rets = np.exp(log_rets[tickers]) - 1

    w = w_target.copy()
    results, weights_held = [], []
    for i, date in enumerate(simple_rets.index):
        turnover = 0.0
        if i > 0 and is_rebalancing_month(date, rebalancing):
            turnover = (w_target - w).abs().sum()
            w = w_target.copy()

        R_i = simple_rets.loc[date]
        R_p = (w * R_i).sum()
        gross = np.log(1 + R_p)
        net = gross + np.log(1 - cost * turnover)

        results.append({"date": date, "gross": gross, "net": net, "turnover": turnover})
        weights_held.append(w.rename(date))
        w = w * (1 + R_i) / (1 + R_p)

    out = pd.DataFrame(results).set_index("date")
    return out, pd.DataFrame(weights_held)


def growth_of_1(log_r):
    g = log_r.cumsum().apply(np.exp)
    start = g.index[0] - pd.DateOffset(months=1)
    return pd.concat([pd.Series(1.0, index=[start]), g])


def max_drawdown(log_r):
    P = growth_of_1(log_r)
    hwm = P.cummax()
    dd = (hwm - P) / hwm
    return dd.max(), dd.idxmax()


def standalone_stats(log_r, rf, k=PERIODS_PER_YEAR):
    ex = log_r - rf
    mdd, mdd_date = max_drawdown(log_r)
    return {
        "Annualized arithmetic average return": k * (np.exp(log_r) - 1).mean(),
        "Annualized mean log return": k * log_r.mean(),
        "Annualized compound return (CAGR)": np.exp(k * log_r.mean()) - 1,
        "Annualized volatility": np.sqrt(k) * log_r.std(),
        "Sharpe ratio": (k * ex.mean()) / (np.sqrt(k) * ex.std()),
        "Maximum drawdown": -mdd,
        "Final value of $1": np.exp(log_r.sum()),
    }


def relative_stats(log_r, log_b, rf, k=PERIODS_PER_YEAR):
    ex, ex_b = log_r - rf, log_b - rf
    beta = ex.cov(ex_b) / ex_b.var()
    alpha_m = ex.mean() - beta * ex_b.mean()
    te = log_r - log_b
    return {
        "Beta (not annualized)": beta,
        "Alpha (annualized)": k * alpha_m,
        "Tracking error (annualized)": np.sqrt(k) * te.std(),
        "Information ratio": (k * te.mean()) / (np.sqrt(k) * te.std()),
    }


PCT_ROWS = ["Annualized arithmetic average return", "Annualized mean log return",
            "Annualized compound return (CAGR)", "Annualized volatility", "Maximum drawdown",
            "Alpha (annualized)", "Tracking error (annualized)"]


def pretty(table):
    """Percentages for return/risk rows, 2 decimals for ratios (same as the notebook)."""
    out = table.copy().astype(object)
    for row in out.index:
        fmt = "{:.2%}" if row in PCT_ROWS else "{:.2f}"
        out.loc[row] = [fmt.format(v) for v in table.loc[row]]
    return out
