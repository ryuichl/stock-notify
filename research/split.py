import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
import strategies as S
from baseline import xirr
from final_values import build


def rebalanced(b, g, cost):
    """B、G 各半，每年第一個交易日再平衡回 50/50"""
    rb, rg = b.pct_change().fillna(0), g.pct_change().fillna(0)
    year = b.index.year
    hb = hg = 0.5
    out = []
    for i in range(len(b)):
        hb *= 1 + rb.iat[i]; hg *= 1 + rg.iat[i]
        if i > 0 and year[i] != year[i - 1]:
            v = hb + hg
            v -= abs(hb - v / 2) * cost
            hb = hg = v / 2
        out.append(hb + hg)
    return pd.Series(out, index=b.index)


def split_on_sell(stage, rl, ru, rc, cost, lag=1):
    """每次跌破 200MA 確認時把部位拆半：一半照 B（現金 → 2/3 年線買槓桿），一半照 G（原型）；站上確認後全部回槓桿"""
    idx = rl.index
    st = stage.reindex(idx).ffill().shift(lag).bfill()
    lev, one, cash = 1.0, 0.0, 0.0
    prev = st.iat[0]
    if prev != "in":
        lev, one, cash = 0.0, 0.5, 0.5
    out = []
    for i in range(len(idx)):
        lev *= 1 + rl.iat[i]; one *= 1 + ru.iat[i]; cash *= 1 + rc.iat[i]
        cur = st.iat[i]
        if cur != prev:
            v = lev + one + cash
            new = [lev, one, cash]
            if cur == "in":
                new = [v, 0.0, 0.0]
            else:
                if prev == "in":
                    new = [0.0, v / 2, v / 2]
                if cur == "l1":
                    new = [new[0] + new[2] / 2, new[1], new[2] / 2]
                elif cur == "l2":
                    new = [new[0] + new[2], new[1], 0.0]
            turnover = sum(abs(x - y) for x, y in zip(new, (lev, one, cash))) / 2
            scale = (v - turnover * cost) / v
            lev, one, cash = (x * scale for x in new)
            prev = cur
        out.append(lev + one + cash)
    return pd.Series(out, index=idx)


class Split:
    """B、G 各半分開操作、不再平衡：結果是兩個帳戶相加"""
    def __init__(self, b, g):
        self.b, self.g, self.index = b, g, b.index


def lump(eq, s, e):
    if isinstance(eq, Split):
        return 0.5 * (eq.b[e] / eq.b[s] + eq.g[e] / eq.g[s])
    return eq[e] / eq[s]


def dca(eq, s, e):
    """回傳 (IRR, 終值)，每月投入 1"""
    ix = eq.index[(eq.index >= s) & (eq.index <= e)]
    buy = ix.to_series().groupby(ix.to_period("M")).head(1).index
    if isinstance(eq, Split):
        val = 0.5 * ((1 / eq.b[buy]).sum() * eq.b[e] + (1 / eq.g[buy]).sum() * eq.g[e])
    else:
        val = (1 / eq[buy]).sum() * eq[e]
    return xirr([(d, -1.0) for d in buy] + [(e, float(val))]), val


def windows(eq, years, start):
    ix = eq.index[eq.index >= start]
    starts = ix.to_series().groupby(ix.to_period("M")).head(1).index
    L, D = [], []
    for s in starts:
        t = s + pd.DateOffset(years=years)
        if t > ix[-1]: break
        e = ix[ix.searchsorted(t)]
        L.append(lump(eq, s, e) ** (1 / years) - 1)
        D.append(dca(eq, s, e)[0])
    return pd.Series(L), pd.Series(D)


def p(x): return f"{x*100:5.1f}%"


def stats_table(title, curves, start):
    print(f"\n### {title}")
    print("| 策略 | 全期 CAGR | 全期定額 IRR | 10年單筆 P10/中位 | 10年定額 P10/中位 | 20年單筆 P10/中位 | 20年定額 P10/中位 |")
    print("|---|---|---|---|---|---|---|")
    for name, eq in curves.items():
        ix = eq.index[eq.index >= start]; s, e = ix[0], ix[-1]
        yrs = (e - s).days / 365.25
        cells = [name, p(lump(eq, s, e) ** (1 / yrs) - 1), p(dca(eq, s, e)[0])]
        for y in (10, 20):
            l, d = windows(eq, y, start)
            cells += ["—", "—"] if len(l) < 3 else [f"{p(l.quantile(.1))} / {p(l.median())}", f"{p(d.quantile(.1))} / {p(d.median())}"]
        print("| " + " | ".join(cells) + " |")


def final_table(title, curves, years):
    names = list(curves)
    print(f"\n### {title}：結算到今天（萬元）")
    print("| 起始 | " + " | ".join(f"單筆100萬 {n}" for n in names) + " | " + " | ".join(f"每月1萬 {n}" for n in names) + " |")
    print("|---|" + "---|" * (2 * len(names)))
    any_eq = curves[names[0]]
    for y in years:
        s = any_eq.index[any_eq.index.searchsorted(pd.Timestamp(f"{y}-01-01"))]; e = any_eq.index[-1]
        L = [f"{100 * lump(curves[n], s, e):,.0f}" for n in names]
        D = [f"{dca(curves[n], s, e)[1]:,.0f}" for n in names]
        print(f"| {s:%Y-%m} | " + " | ".join(L) + " | " + " | ".join(D) + " |")


if __name__ == "__main__":
    for mkt, lev, label, recent in [("us", 3, "美股 QQQ / 3x", "2010-02-12"), ("tw", 2, "台股 0050 / 2x", "2016-01-04")]:
        c = build(mkt, lev)
        cost = 0.003 if mkt == "tw" else 0.0005
        sig, u, cash, borrow, actual = S.market(mkt)
        st = S.stages(sig)
        idx = st.index.intersection(u.index)
        rl = S.lev_returns(u, borrow, lev, actual).reindex(idx).fillna(0)
        curves = {"原型": c["原型"], "B": c["B 現行"], "G": c["G"],
                  "I 跌破時拆半": split_on_sell(st, rl, u.reindex(idx).fillna(0), cash.reindex(idx).fillna(0), cost),
                  "各半每年再平衡": rebalanced(c["B 現行"], c["G"], cost)}
        stats_table(f"{label}・長期", curves, c["原型"].index[0])
        stats_table(f"{label}・實際槓桿 ETF {recent[:4]}~", curves, pd.Timestamp(recent))
        final_table(label, curves, [2000, 2001, 2003, 2005, 2008, 2009, 2010, 2012, 2014, 2016, 2018, 2020, 2022, 2024])
