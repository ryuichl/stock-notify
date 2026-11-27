import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
from data import closes, tw50_total_return, us_cash_rate


def synth(under_ret, lev, rf_daily, fee):
    return lev * under_ret - (lev - 1) * rf_daily - fee / 252


def cagr(r):
    eq = (1 + r).cumprod(); yrs = (r.index[-1] - r.index[0]).days / 365.25
    return eq.iloc[-1] ** (1 / yrs) - 1


if __name__ == "__main__":
    qqq_r = closes("QQQ").pct_change().dropna()
    rf = us_cash_rate().reindex(qqq_r.index).ffill().fillna(0)
    for t, lev, fee, start in [("TQQQ", 3, 0.0095, "2010-02-12"), ("QLD", 2, 0.0095, "2006-06-22")]:
        act = closes(t).pct_change().dropna()[start:]
        syn = synth(qqq_r, lev, rf, fee).reindex(act.index)
        print(f"{t}（{act.index[0]:%Y-%m-%d}~）實際 CAGR {cagr(act)*100:.2f}%｜合成 {cagr(syn)*100:.2f}%｜日報酬相關 {act.corr(syn):.4f}")
    tw50, _ = tw50_total_return(); tw_r = tw50.pct_change().dropna()
    twii_r = closes("^TWII").pct_change().dropna()
    gap = cagr(tw_r) - cagr(twii_r.reindex(tw_r.index).fillna(0))
    print(f"0050 含息 vs 大盤價格 CAGR 差（2009~）：{gap*100:.2f}%/年")
    act = closes("00631L.TW").pct_change().dropna()["2016-01-04":]
    for rf_tw in (0.01, 0.015, 0.02):
        syn = synth(tw_r, 2, rf_tw / 252, 0.01).reindex(act.index)
        print(f"00631L 實際 CAGR {cagr(act)*100:.2f}%｜合成(台幣利率 {rf_tw:.1%}) {cagr(syn)*100:.2f}%｜相關 {act.corr(syn):.4f}")
