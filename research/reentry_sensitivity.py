import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
import strategies as S
from reentry import confirmed, simulate_weights


def lump_windows(eq, years=10):
    starts = eq.groupby(eq.index.to_period("M")).head(1).index
    r = []
    for s in starts:
        t = s + pd.DateOffset(years=years)
        if t > eq.index[-1]: break
        e = eq.index[eq.index.searchsorted(t)]
        r.append((eq[e] / eq[s]) ** (1 / years) - 1)
    return pd.Series(r)


def cagr(eq):
    return (eq.iloc[-1] / eq.iloc[0]) ** (365.25 / (eq.index[-1] - eq.index[0]).days) - 1


def run(mkt, recent):
    sig, u, cash, borrow, actual = S.market(mkt)
    st = S.stages(sig)
    idx = st.index.intersection(u.index)
    cost = 0.003 if mkt == "tw" else 0.0005
    lev = 3 if mkt == "us" else 2
    rets = pd.DataFrame({"lev": S.lev_returns(u, borrow, lev, actual).reindex(idx).fillna(0),
                         "one": u.reindex(idx).fillna(0)})
    px = sig.reindex(idx)
    vol20 = sig.pct_change().rolling(20).std().reindex(idx) * 252 ** 0.5
    below = st.reindex(idx).ffill() != "in"

    def eq_for(cond):
        on = (~below) | (below & cond)
        t = pd.DataFrame({"lev": on.astype(float), "one": (~on).astype(float)}, index=idx)
        return simulate_weights(t, rets, cost)

    def row(label, eq):
        l = lump_windows(eq)
        n = 0
        print(f"| {label} | {l.quantile(.1)*100:.1f}% / {l.median()*100:.1f}% | {cagr(eq)*100:.1f}% | {cagr(eq[recent:])*100:.1f}% |")

    print("| 設定 | 長期 10年單筆 P10/中位 | 長期 CAGR | 近期 CAGR |\n|---|---|---|---|")
    row("跌破換原型（無提前買回）", eq_for(pd.Series(False, index=idx)))
    for ma in (20, 30, 50, 100):
        above = confirmed((px > sig.rolling(ma).mean().reindex(idx)).fillna(False))
        row(f"4A 站上 {ma}MA", eq_for(above))
    for ma in (30, 50, 100):
        m = sig.rolling(ma).mean().reindex(idx)
        for v in (0.20, 0.25, 0.30, 0.35):
            row(f"5A 波動<{v:.0%} 且站上 {ma}MA", eq_for(confirmed(((vol20 < v) & (px > m)).fillna(False))))


if __name__ == "__main__":
    print("### 美股 TQQQ（近期 = 2010~）")
    run("us", "2010-02-12")
    print("\n### 台股 00631L（近期 = 2016~）")
    run("tw", "2016-01-04")
