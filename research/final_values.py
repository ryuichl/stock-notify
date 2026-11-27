import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
import strategies as S

NAMES = {"原型": "原型買進持有", "B 現行": "B 現行(分層槓桿50/50)", "G": "G 跌破200MA改抱1x"}


def build(mkt, lev):
    sig, u, cash, borrow, actual = S.market(mkt)
    rl = S.lev_returns(u, borrow, lev, actual)
    st = S.stages(sig)
    idx = st.index.intersection(u.index)
    cost = 0.003 if mkt == "tw" else 0.0005
    args = [rl.reindex(idx).fillna(0), u.reindex(idx).fillna(0), cash.reindex(idx).fillna(0), cost]
    return {k: S.simulate(st, S.STRATS[v], *args) for k, v in NAMES.items()}


def table(title, cs, years):
    end = cs["原型"].index[-1]
    print(f"\n### {title}（算到 {end:%Y-%m-%d}）")
    print("| 起始 | 單筆 100 萬：原型 | B 現行 | G | 勝者 | 每月 1 萬：投入 | 原型 | B 現行 | G | 勝者 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for y in years:
        s = cs["原型"].index[cs["原型"].index.searchsorted(pd.Timestamp(f"{y}-01-01"))]
        lump, dca = {}, {}
        for k, eq in cs.items():
            e = eq[s:]
            lump[k] = 100 * e.iloc[-1] / e.iloc[0]
            buy = e.groupby(e.index.to_period("M")).head(1).index
            dca[k] = (1 / e[buy]).sum() * e.iloc[-1]
            n = len(buy)
        wl = "B" if lump["B 現行"] > lump["G"] else "G"
        wd = "B" if dca["B 現行"] > dca["G"] else "G"
        f = lambda x: f"{x:,.0f}"
        print(f"| {s:%Y-%m} | {f(lump['原型'])} | {f(lump['B 現行'])} | {f(lump['G'])} | {wl} | {n} | "
              f"{f(dca['原型'])} | {f(dca['B 現行'])} | {f(dca['G'])} | {wd} |")


if __name__ == "__main__":
    us = build("us", 3)
    table("美股 QQQ / 3x（2010 前合成）", us, range(2000, 2026))
    tw = build("tw", 2)
    table("台股 0050 / 2x（2016 前合成）", tw, range(1998, 2026))
