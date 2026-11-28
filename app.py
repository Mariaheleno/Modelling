import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from strategy import load_prices, backtest, metrics

st.set_page_config(page_title="Portfolio Backtest", layout="wide")
st.title("Backtest do portfolio vs benchmark")

# ---- Sidebar: pressupostos que o utilizador pode alterar ----
sb = st.sidebar
tickers = [t.strip().upper() for t in sb.text_input("Ativos (ETFs)", "SPY,EFA,EEM,AGG,GLD").split(",")]
bench_t = sb.text_input("Benchmark", "SPY").strip().upper()
start = sb.date_input("Início", pd.Timestamp("2010-01-01"))
end = sb.date_input("Fim", pd.Timestamp("2025-12-31"))
rule = sb.selectbox("Regra de alocação", ["Inverse volatility", "Equal weight"])
lookback = sb.slider("Janela de volatilidade (dias)", 20, 252, 60)
freq = sb.selectbox("Rebalanceamento", ["M", "Q", "Y"], format_func=lambda x: {"M": "Mensal", "Q": "Trimestral", "Y": "Anual"}[x])
tc = sb.slider("Custos de transação (bps por unidade de turnover)", 0, 100, 10)
rf = sb.number_input("Taxa sem risco anual (%)", 0.0, 10.0, 0.0) / 100

@st.cache_data(show_spinner="A descarregar dados...")
def get(tks, s, e):
    return load_prices(tks, s, e)

px = get(tuple(dict.fromkeys(tickers + [bench_t])), str(start), str(end))
rets = px.pct_change().dropna()
port = backtest(rets[tickers], rule, lookback, freq, tc)
bench = rets[bench_t].loc[port.index]          # mesma janela para os dois

# ---- Gráfico: ambos começam em 1 ----
fig = go.Figure()
for s, name in [(port, "Portfolio"), (bench, f"Benchmark ({bench_t})")]:
    fig.add_scatter(x=s.index, y=(1 + s).cumprod(), name=name)
fig.update_layout(title="Performance cumulativa (início = 1)", yaxis_title="Valor", hovermode="x unified")
st.plotly_chart(fig, use_container_width=True)

# ---- Tabela de métricas ----
m = pd.DataFrame({"Portfolio": metrics(port, bench, rf), "Benchmark": metrics(bench, bench, rf)})
st.dataframe(m.style.format("{:.3f}"), use_container_width=True)
st.caption("Retornos diários; anualização ×252 (média) e ×√252 (vol); beta não anualizado; "
           "pesos decididos em t com dados até t e aplicados em t+1.")
