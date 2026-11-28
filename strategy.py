"""Lógica da estratégia. Importada pelo notebook E pela app -> resultados idênticos."""
import numpy as np
import pandas as pd

TD = 252  # dias de negociação por ano (pressuposto)


def load_prices(tickers, start, end):
    """Preços diários ajustados (dividendos/splits) via API do Yahoo Finance."""
    import yfinance as yf
    px = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False)["Close"]
    return px.dropna(how="any")


def target_weights(rets, rule, lookback):
    """Pesos-alvo usando APENAS dados até à data atual (sem look-ahead)."""
    n = rets.shape[1]
    if rule == "Equal weight":
        return np.full(n, 1 / n)
    vol = rets.iloc[-lookback:].std().values  # inverse-volatility
    w = 1 / vol
    return w / w.sum()


def backtest(rets, rule="Inverse volatility", lookback=60, freq="M", tc_bps=10):
    """Devolve retornos diários líquidos de custos. Decisão em t, aplicada em t+1."""
    rebal = set(rets.groupby(rets.index.to_period(freq)).tail(1).index)
    w, pending_cost, out = None, 0.0, {}
    for i, (t, r) in enumerate(rets.iterrows()):
        if w is not None:                       # posição já aberta: ganha o retorno de t
            pr = float(w @ r.values) - pending_cost
            out[t] = pr
            w = w * (1 + r.values) / (1 + float(w @ r.values))  # pesos derivam com o mercado
            pending_cost = 0.0
        if t in rebal and i + 1 >= lookback:    # fecho de t: informação disponível até t
            new = target_weights(rets.iloc[: i + 1], rule, lookback)
            turnover = np.abs(new - (w if w is not None else 0)).sum()
            pending_cost = turnover * tc_bps / 1e4   # custo pago no dia seguinte
            w = new
    return pd.Series(out, name="Portfolio")


def metrics(port, bench, rf_annual=0.0):
    """Medidas do enunciado. Beta NÃO anualizado; alpha anualizado (Jensen)."""
    rf = (1 + rf_annual) ** (1 / TD) - 1
    p, b = port - rf, bench - rf                       # retornos em excesso
    beta = np.cov(p, b)[0, 1] / b.var()
    active = port - bench
    cum = (1 + port).cumprod()
    return {
        "Retorno médio anualizado": port.mean() * TD,
        "Volatilidade anualizada": port.std() * np.sqrt(TD),
        "Sharpe": p.mean() * TD / (port.std() * np.sqrt(TD)),
        "Alpha (anual.)": (p.mean() - beta * b.mean()) * TD,
        "Beta": beta,
        "Information ratio": active.mean() * TD / (active.std() * np.sqrt(TD)),
        "Max drawdown": (cum / cum.cummax() - 1).min(),
    }
