import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
from data import closes, tw50_total_return, us_cash_rate

YEAR = 252


def lump_stats(px, rf_daily=None):
    r = px.pct_change().dropna()
    eq = px / px.iloc[0]
    yrs = (px.index[-1] - px.index[0]).days / 365.25
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * YEAR ** 0.5
    ex = r - (rf_daily.reindex(r.index).ffill().fillna(0) if rf_daily is not None else 0)
    sharpe = ex.mean() / r.std() * YEAR ** 0.5
    dd = eq / eq.cummax() - 1
    under = (dd < 0).astype(int)
    longest = under.groupby((under == 0).cumsum()).cumsum().max() / YEAR
    worst1y = (px / px.shift(YEAR) - 1).min()
    return dict(CAGR=cagr, 波動=vol, Sharpe=sharpe, 最大回撤=dd.min(), Calmar=cagr / -dd.min(),
                最長套牢年=longest, 最差一年=worst1y, 終值倍數=eq.iloc[-1])


def xirr(flows):
    """flows: [(date, amount)]，投入為負、終值為正"""
    t0 = flows[0][0]
    def npv(rate):
        return sum(a / (1 + rate) ** ((d - t0).days / 365.25) for d, a in flows)
    lo, hi = -0.99, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if npv(mid) > 0: lo = mid
        else: hi = mid
    return mid


def dca(px):
    """每月第一個交易日收盤投入 1 元"""
    buy_days = px.groupby(px.index.to_period("M")).head(1).index
    units = (1 / px[buy_days]).reindex(px.index).fillna(0).cumsum()
    invested = pd.Series(1.0, index=buy_days).reindex(px.index).fillna(0).cumsum()
    value = units * px
    flows = [(d, -1.0) for d in buy_days] + [(px.index[-1], float(value.iloc[-1]))]
    vdd = value / value.cummax() - 1
    return dict(IRR=xirr(flows), 投入=invested.iloc[-1], 終值=value.iloc[-1],
                終值投入比=value.iloc[-1] / invested.iloc[-1],
                最大浮虧=(value / invested - 1).min(), 市值最大回撤=vdd.min())


def rolling(px, years=10):
    starts = px.groupby(px.index.to_period("M")).head(1).index
    rows = []
    for s in starts:
        e = s + pd.DateOffset(years=years)
        if e > px.index[-1]: break
        w = px[s:e]
        rows.append(((w.iloc[-1] / w.iloc[0]) ** (1 / years) - 1, dca(w)["IRR"]))
    df = pd.DataFrame(rows, columns=["lump", "dca"])
    return df


def fmt_pct(x): return f"{x*100:6.1f}%"


def report(title, px, rf=None):
    px = px.dropna()
    L, D = lump_stats(px, rf), dca(px)
    print(f"\n### {title}（{px.index[0]:%Y-%m-%d} ~ {px.index[-1]:%Y-%m-%d}）")
    print(f"- 單筆買進持有：CAGR {fmt_pct(L['CAGR'])}｜波動 {fmt_pct(L['波動'])}｜Sharpe {L['Sharpe']:.2f}｜"
          f"最大回撤 {fmt_pct(L['最大回撤'])}｜Calmar {L['Calmar']:.2f}｜最長套牢 {L['最長套牢年']:.1f} 年｜"
          f"最差一年 {fmt_pct(L['最差一年'])}｜終值 {L['終值倍數']:.1f}x")
    print(f"- 定期定額（每月 1 元）：IRR {fmt_pct(D['IRR'])}｜投入 {D['投入']:.0f}｜終值 {D['終值']:.0f}"
          f"（{D['終值投入比']:.2f}x）｜最大浮虧 {fmt_pct(D['最大浮虧'])}｜市值最大回撤 {fmt_pct(D['市值最大回撤'])}")
    R = rolling(px)
    if len(R):
        q = R.quantile([0, 0.1, 0.5, 0.9, 1])
        print(f"- 任意 10 年（{len(R)} 個起點）單筆 CAGR：最差 {fmt_pct(q.lump[0])}｜P10 {fmt_pct(q.lump[0.1])}｜"
              f"中位 {fmt_pct(q.lump[0.5])}｜P90 {fmt_pct(q.lump[0.9])}｜最好 {fmt_pct(q.lump[1])}")
        print(f"  定期定額 IRR：最差 {fmt_pct(q.dca[0])}｜P10 {fmt_pct(q.dca[0.1])}｜"
              f"中位 {fmt_pct(q.dca[0.5])}｜P90 {fmt_pct(q.dca[0.9])}｜最好 {fmt_pct(q.dca[1])}")


if __name__ == "__main__":
    qqq, rf = closes("QQQ"), us_cash_rate()
    tw50, fixed = tw50_total_return()
    twii = closes("^TWII")
    report("QQQ 含息・全期", qqq, rf)
    report("QQQ 含息・TQQQ 同期", qqq["2010-02-11":], rf)
    report("0050 含息（清理後）・全期", tw50)
    report("0050 含息（清理後）・00631L 同期", tw50["2016-01-01":])
    report("台股大盤（不含息，僅參考）・全期", twii)
    print(f"\n（0050 清理掉 {fixed} 筆錯價日）")
