import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
import strategies as S
from split import split_on_sell, lump, dca, windows, p


def market_curves(mkt):
    sig, u, cash, borrow, actual = S.market(mkt)
    st = S.stages(sig)
    idx = st.index.intersection(u.index)
    cost = 0.003 if mkt == "tw" else 0.0005
    ru, rc = u.reindex(idx).fillna(0), cash.reindex(idx).fillna(0)
    lev = 3 if mkt == "us" else 2
    rl = S.lev_returns(u, borrow, lev, actual).reindex(idx).fillna(0)
    args = (rl, ru, rc, cost)
    hold = lambda r: (1 + r).cumprod()
    if mkt == "us":
        out = {"QQQ 持有": hold(ru),
               "QLD 持有": hold(S.lev_returns(u, borrow, 2, actual).reindex(idx).fillna(0)),
               "TQQQ 持有": hold(rl)}
    else:
        out = {"0050 持有": hold(ru), "00631L 持有": hold(rl)}
    out["跌破換現金"] = S.simulate(st, S.STRATS["A 只做 200MA"], *args)
    out["分層抄底（現行）"] = S.simulate(st, S.STRATS["B 現行(分層槓桿50/50)"], *args)
    out["跌破換原型"] = S.simulate(st, S.STRATS["G 跌破200MA改抱1x"], *args)
    out["各半混合"] = split_on_sell(st, *args)
    return out


def period_cells(eq, start):
    ix = eq.index[eq.index >= start]; s, e = ix[0], ix[-1]
    yrs = (e - s).days / 365.25
    w = eq[s:] / eq[s]
    cells = [p(lump(eq, s, e) ** (1 / yrs) - 1), p(dca(eq, s, e)[0])]
    for y in (10, 20):
        l, d = windows(eq, y, start)
        cells.append("—" if len(l) < 3 else f"{p(l.quantile(.1))} / {p(l.median())}")
    cells.append(p((w / w.cummax() - 1).min()))
    return cells


def final_cells(eq, years):
    out = []
    for y in years:
        s = eq.index[eq.index.searchsorted(pd.Timestamp(f"{y}-01-01"))]
        out.append(f"{100 * eq.iloc[-1] / eq[s]:,.0f}")
    return out


def big_table(title, curves, long_label, recent_label, recent, years):
    end = next(iter(curves.values())).index[-1]
    print(f"\n### {title}（算到 {end:%Y-%m-%d}）\n")
    print("**績效**\n")
    print(f"| 策略 | {long_label} CAGR | 定額 IRR | 10年單筆 P10/中位 | 20年單筆 P10/中位 | 最大回撤 "
          f"| {recent_label} CAGR | 定額 IRR | 10年單筆 P10/中位 | 最大回撤 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, eq in curves.items():
        L = period_cells(eq, eq.index[0])
        R = period_cells(eq, pd.Timestamp(recent))
        print(f"| {name} | " + " | ".join(L) + " | " + " | ".join([R[0], R[1], R[2], R[4]]) + " |")
    print("\n**單筆 100 萬結算到今天（萬元）**\n")
    print("| 策略 | " + " | ".join(f"{y} 年初" for y in years) + " |")
    print("|---|" + "---|" * len(years))
    for name, eq in curves.items():
        print(f"| {name} | " + " | ".join(final_cells(eq, years)) + " |")


if __name__ == "__main__":
    years = [2000, 2003, 2005, 2008, 2010, 2013, 2016, 2020, 2022, 2024]
    big_table("美股：QQQ 訊號，策略用 TQQQ", market_curves("us"),
              "長期 2000~", "實際 TQQQ 2010~", "2010-02-12", years)
    big_table("台股：大盤訊號，策略用 00631L", market_curves("tw"),
              "長期 1998~", "實際 00631L 2016~", "2016-01-04", years)
