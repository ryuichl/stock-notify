import pandas as pd
import yfinance as yf


def closes(ticker, start="1990-01-01"):
    c = yf.download(ticker, start=start, progress=False, auto_adjust=True)["Close"].squeeze().dropna()
    if c.index.tz is not None:
        c.index = c.index.tz_localize(None)
    return c


def tw50_total_return():
    """Yahoo 的 0050 有錯價（如 2014-01-02 單日 -75%），超過當時漲跌幅限制的日報酬改用大盤當天報酬"""
    r = closes("0050.TW").pct_change().dropna()
    tw = closes("^TWII").pct_change().reindex(r.index)
    limit = pd.Series(0.07, index=r.index)
    limit[r.index >= "2015-06-01"] = 0.10
    bad = r.abs() > limit + 0.005
    r[bad] = tw[bad]
    return (1 + r).cumprod(), int(bad.sum())


def us_cash_rate():
    """^IRX 13 週國庫券年化殖利率（%）→ 日報酬"""
    return closes("^IRX") / 100 / 252
