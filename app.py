import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import strategy as S

st.set_page_config(page_title="Global Equity Portfolio - Backtest", layout="wide")
st.title("Global Equity Portfolio: backtest vs. benchmarks")
st.caption("Change the weights, the rebalancing rule or the costs and see how the historical "
           "performance would have been. Same calculations as the notebook.")


@st.cache_data(show_spinner="Downloading data (Yahoo Finance + FRED)...")
def get_data():
    return S.load_data()


log_returns, rf = get_data()

sb = st.sidebar
sb.header("Assumptions")

sb.subheader("Portfolio weights (%)")
for t, w in S.TARGET_WEIGHTS.items():
    st.session_state.setdefault(f"w_{t}", int(round(100 * w)))


def reset_weights():                                   
    for t, w in S.TARGET_WEIGHTS.items():
        st.session_state[f"w_{t}"] = int(round(100 * w))


raw_w = {t: sb.slider(t, 0, 100, key=f"w_{t}") for t in S.PORTFOLIO_TICKERS}
sb.button("Reset to the group's weights", on_click=reset_weights)

total = sum(raw_w.values())
if total == 0:
    st.error("At least one weight must be above 0.")
    st.stop()
weights = {t: v / total for t, v in raw_w.items()}     # weights are rescaled to add up to 100%
sb.caption(f"Sum of the sliders: {total}%. " + ("" if total == 100 else "Weights are rescaled to 100%: "
           + ", ".join(f"{t} {100 * w:.1f}%" for t, w in weights.items())))

sb.subheader("Implementation")
rebalancing = sb.selectbox("Rebalancing", ["annual", "quarterly", "monthly", "never"], index=0) 
cost = sb.slider("Transaction cost (% of value traded)", 0.0, 1.0, 0.10, 0.05) / 100 
bt_user, _ = S.backtest(log_returns, weights, rebalancing, cost)
bt_group, _ = S.backtest(log_returns, S.TARGET_WEIGHTS, S.REBALANCING, S.TRANSACTION_COST) 
series = {
    "Your portfolio": bt_user["net"],
    "Group's portfolio (original weights)": bt_group["net"],
    "SPY (S&P 500)": log_returns["SPY"],
    "ACWI (MSCI All Country World)": log_returns["ACWI"],
}

style = {"Your portfolio": dict(width=3), "Group's portfolio (original weights)": dict(width=2, dash="dash"),
         "SPY (S&P 500)": dict(width=1.5), "ACWI (MSCI All Country World)": dict(width=1.5)}
fig = go.Figure()
for name, r in series.items():
    g = S.growth_of_1(r)
    fig.add_trace(go.Scatter(x=g.index, y=g.values, name=name, line=style[name]))
fig.update_layout(title=f"Growth of $1 ({log_returns.index[0]:%b %Y} - {log_returns.index[-1]:%b %Y})",
                  yaxis_title="Value of $1 invested", hovermode="x unified", height=480,
                  legend=dict(orientation="h", y=-0.15))
st.plotly_chart(fig)
st.caption(f"The group's portfolio is fixed (original weights, {S.REBALANCING} rebalancing, "
           f"{S.TRANSACTION_COST:.2%} cost) and does not change with the sidebar. "
           "Weights, rebalancing and cost only change *your* portfolio.")

st.subheader("Table 1 - Performance")
t1 = pd.DataFrame({name: S.standalone_stats(r, rf) for name, r in series.items()})
st.dataframe(S.pretty(t1))

st.subheader("Table 2 - Performance relative to the benchmarks")
t2 = pd.DataFrame({
    "Your portfolio vs SPY": S.relative_stats(series["Your portfolio"], series["SPY (S&P 500)"], rf),
    "Your portfolio vs ACWI": S.relative_stats(series["Your portfolio"], series["ACWI (MSCI All Country World)"], rf),
    "Group's portfolio vs SPY": S.relative_stats(series["Group's portfolio (original weights)"], series["SPY (S&P 500)"], rf),
    "Group's portfolio vs ACWI": S.relative_stats(series["Group's portfolio (original weights)"], series["ACWI (MSCI All Country World)"], rf),
})
st.dataframe(S.pretty(t2))

st.caption("Monthly log returns; means annualized x12, volatilities x sqrt(12); beta is not annualized; "
           "risk-free rate = 3-month T-bill (FRED TB3MS); portfolios are net of transaction costs. "
           "Weights are fixed ex-ante and drift between rebalancing dates, so there is no look-ahead bias. "
           "Past performance does not guarantee future results.")
